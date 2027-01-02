//! Dynamically loaded Vulkan 1.3 Hardware Abstraction Layer (`vulkan-1.dll`) with zero external
//! crates (`GEN-004`, `GPU-001`..`GPU-008`).
//!
//! Supports:
//! - Physical GPU discovery (`VkPhysicalDeviceProperties`, extensions, timeline semaphores).
//! - Real `VkDevice` + hardware Timeline `VkSemaphore` (`VK_SEMAPHORE_TYPE_TIMELINE`).
//! - Live Slang SPIR-V 1.5 compute shader execution (`VkShaderModule` + `VkComputePipeline`)
//!   and VRAM buffer readback (`visbuffer_cull.slang`).
//! - Real Win32 `VkSurfaceKHR` + `VkSwapchainKHR` image acquisition, transition, clear, and present.

use monorok_rhi::{DeviceCapabilities, RhiError, SurfaceDesc};

#[cfg(any(target_os = "windows", target_os = "linux"))]
pub(crate) mod imp {
    use std::ffi::{c_char, c_void, CStr, CString};
    use std::mem::{size_of, transmute_copy, zeroed};
    use std::ptr::{addr_of, addr_of_mut, copy_nonoverlapping, null, null_mut};

    use super::{DeviceCapabilities, RhiError, SurfaceDesc};

    type Hmodule = isize;
    type VkInstance = usize;
    type VkPhysicalDevice = usize;
    pub(crate) type VkDevice = usize;
    pub(crate) type VkQueue = usize;
    pub(crate) type VkCommandBuffer = usize;

    pub(crate) type VkSemaphore = u64;
    pub(crate) type VkFence = u64;
    pub(crate) type VkCommandPool = u64;
    pub(crate) type VkBuffer = u64;
    pub(crate) type VkDeviceMemory = u64;
    pub(crate) type VkShaderModule = u64;
    pub(crate) type VkDescriptorSetLayout = u64;
    pub(crate) type VkPipelineLayout = u64;
    pub(crate) type VkPipeline = u64;
    pub(crate) type VkDescriptorPool = u64;
    pub(crate) type VkDescriptorSet = u64;
    pub(crate) type VkSurfaceKHR = u64;
    pub(crate) type VkSwapchainKHR = u64;
    pub(crate) type VkImage = u64;
    pub(crate) type VkImageView = u64;
    pub(crate) type VkSampler = u64;
    pub(crate) type VkQueryPool = u64;
    pub(crate) type VkResult = i32;

    pub(crate) const VK_SUCCESS: VkResult = 0;
    pub(crate) const VK_SUBOPTIMAL_KHR: VkResult = 1_000_001_003;
    pub(crate) const VK_ERROR_OUT_OF_DATE_KHR: VkResult = -1_000_001_004;
    pub(crate) const VK_ERROR_DEVICE_LOST: VkResult = -4;

    const VK_API_VERSION_1_3: u32 = (1 << 22) | (3 << 12);
    const VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU: u32 = 2;
    const VK_QUEUE_GRAPHICS_BIT: u32 = 0x0000_0001;
    const VK_QUEUE_COMPUTE_BIT: u32 = 0x0000_0002;
    const VK_QUEUE_TRANSFER_BIT: u32 = 0x0000_0004;

    pub(crate) const VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT: u32 = 0x0000_0002;
    pub(crate) const VK_COMMAND_BUFFER_LEVEL_PRIMARY: u32 = 0;
    pub(crate) const VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT: u32 = 0x0000_0001;

    const VK_SEMAPHORE_TYPE_TIMELINE: u32 = 1;
    const VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT: u32 = 0x0000_0010;
    pub(crate) const VK_BUFFER_USAGE_TRANSFER_DST_BIT: u32 = 0x0000_0002;
    pub(crate) const VK_BUFFER_USAGE_STORAGE_BUFFER_BIT: u32 = 0x0000_0020;
    pub(crate) const VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT: u32 = 0x0000_0100;
    const VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT: u32 = 0x0000_0001;
    const VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT: u32 = 0x0000_0002;
    const VK_MEMORY_PROPERTY_HOST_COHERENT_BIT: u32 = 0x0000_0004;

    pub(crate) const VK_SHADER_STAGE_COMPUTE_BIT: u32 = 0x0000_0020;
    pub(crate) const VK_PIPELINE_BIND_POINT_COMPUTE: u32 = 1;
    pub(crate) const VK_DESCRIPTOR_TYPE_SAMPLER: u32 = 0;
    pub(crate) const VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE: u32 = 2;
    const VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER: u32 = 6;
    pub(crate) const VK_DESCRIPTOR_TYPE_STORAGE_BUFFER: u32 = 7;

    const VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT: u32 = 0x0000_0010;
    pub(crate) const VK_IMAGE_USAGE_TRANSFER_SRC_BIT: u32 = 0x0000_0001;
    pub(crate) const VK_IMAGE_USAGE_TRANSFER_DST_BIT: u32 = 0x0000_0002;
    pub(crate) const VK_IMAGE_USAGE_SAMPLED_BIT: u32 = 0x0000_0004;
    pub(crate) const VK_FORMAT_R8G8B8A8_UNORM: u32 = 37;
    pub(crate) const VK_FORMAT_R8G8B8A8_SRGB: u32 = 43;
    pub(crate) const VK_FORMAT_B8G8R8A8_UNORM: u32 = 44;
    pub(crate) const VK_FORMAT_B8G8R8A8_SRGB: u32 = 50;
    pub(crate) const VK_FORMAT_BC1_RGBA_UNORM_BLOCK: u32 = 133;
    pub(crate) const VK_FORMAT_BC1_RGBA_SRGB_BLOCK: u32 = 134;
    pub(crate) const VK_FORMAT_BC2_UNORM_BLOCK: u32 = 135;
    pub(crate) const VK_FORMAT_BC2_SRGB_BLOCK: u32 = 136;
    pub(crate) const VK_FORMAT_BC3_UNORM_BLOCK: u32 = 137;
    pub(crate) const VK_FORMAT_BC3_SRGB_BLOCK: u32 = 138;
    pub(crate) const VK_FORMAT_BC4_UNORM_BLOCK: u32 = 139;
    pub(crate) const VK_FORMAT_BC5_UNORM_BLOCK: u32 = 141;
    pub(crate) const VK_FORMAT_BC6H_UFLOAT_BLOCK: u32 = 143;
    pub(crate) const VK_FORMAT_BC7_UNORM_BLOCK: u32 = 145;
    pub(crate) const VK_FORMAT_BC7_SRGB_BLOCK: u32 = 146;
    pub(crate) const VK_IMAGE_LAYOUT_UNDEFINED: u32 = 0;
    pub(crate) const VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL: u32 = 5;
    pub(crate) const VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL: u32 = 6;
    pub(crate) const VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL: u32 = 7;
    pub(crate) const VK_IMAGE_LAYOUT_PRESENT_SRC_KHR: u32 = 1_000_001_002;
    pub(crate) const VK_FILTER_LINEAR: u32 = 1;
    pub(crate) const VK_IMAGE_ASPECT_COLOR_BIT: u32 = 0x0000_0001;
    pub(crate) const VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT: u32 = 0x0000_0001;
    pub(crate) const VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT: u32 = 0x0000_0002;
    pub(crate) const VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT: u32 = 0x0000_0800;
    pub(crate) const VK_PIPELINE_STAGE_TRANSFER_BIT: u32 = 0x0000_1000;
    pub(crate) const VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT: u32 = 0x0000_2000;
    pub(crate) const VK_ACCESS_INDIRECT_COMMAND_READ_BIT: u32 = 0x0000_0001;
    pub(crate) const VK_ACCESS_SHADER_READ_BIT: u32 = 0x0000_0020;
    pub(crate) const VK_ACCESS_SHADER_WRITE_BIT: u32 = 0x0000_0040;
    pub(crate) const VK_ACCESS_TRANSFER_WRITE_BIT: u32 = 0x0000_1000;

    pub(crate) const VK_QUERY_TYPE_TIMESTAMP: u32 = 2;
    pub(crate) const VK_QUERY_RESULT_64_BIT: u32 = 0x0000_0001;
    pub(crate) const VK_QUERY_RESULT_WAIT_BIT: u32 = 0x0000_0002;

    const VK_PRESENT_MODE_IMMEDIATE_KHR: u32 = 0;
    const VK_PRESENT_MODE_MAILBOX_KHR: u32 = 1;
    const VK_PRESENT_MODE_FIFO_KHR: u32 = 2;
    const VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR: u32 = 0x0000_0001;

    const STYPE_APPLICATION_INFO: u32 = 0;
    const STYPE_INSTANCE_CREATE_INFO: u32 = 1;
    const STYPE_DEVICE_QUEUE_CREATE_INFO: u32 = 2;
    const STYPE_DEVICE_CREATE_INFO: u32 = 3;
    pub(crate) const STYPE_SUBMIT_INFO: u32 = 4;
    pub(crate) const STYPE_MEMORY_ALLOCATE_INFO: u32 = 5;
    const STYPE_FENCE_CREATE_INFO: u32 = 8;
    pub(crate) const STYPE_SEMAPHORE_CREATE_INFO: u32 = 9;
    pub(crate) const STYPE_QUERY_POOL_CREATE_INFO: u32 = 11;
    pub(crate) const STYPE_BUFFER_CREATE_INFO: u32 = 12;
    pub(crate) const STYPE_IMAGE_CREATE_INFO: u32 = 14;
    pub(crate) const STYPE_IMAGE_VIEW_CREATE_INFO: u32 = 15;
    pub(crate) const STYPE_SHADER_MODULE_CREATE_INFO: u32 = 16;
    pub(crate) const STYPE_PIPELINE_SHADER_STAGE_CREATE_INFO: u32 = 18;
    pub(crate) const STYPE_COMPUTE_PIPELINE_CREATE_INFO: u32 = 29;
    pub(crate) const STYPE_PIPELINE_LAYOUT_CREATE_INFO: u32 = 30;
    pub(crate) const STYPE_SAMPLER_CREATE_INFO: u32 = 31;
    pub(crate) const STYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO: u32 = 32;
    pub(crate) const STYPE_DESCRIPTOR_POOL_CREATE_INFO: u32 = 33;
    pub(crate) const STYPE_DESCRIPTOR_SET_ALLOCATE_INFO: u32 = 34;
    pub(crate) const STYPE_WRITE_DESCRIPTOR_SET: u32 = 35;
    pub(crate) const STYPE_COMMAND_POOL_CREATE_INFO: u32 = 39;
    pub(crate) const STYPE_COMMAND_BUFFER_ALLOCATE_INFO: u32 = 40;
    pub(crate) const STYPE_COMMAND_BUFFER_BEGIN_INFO: u32 = 42;
    pub(crate) const STYPE_IMAGE_MEMORY_BARRIER: u32 = 45;
    pub(crate) const STYPE_MEMORY_BARRIER: u32 = 46;
    const STYPE_SWAPCHAIN_CREATE_INFO_KHR: u32 = 1_000_001_000;
    pub(crate) const STYPE_PRESENT_INFO_KHR: u32 = 1_000_001_001;
    #[cfg(target_os = "linux")]
    const STYPE_XLIB_SURFACE_CREATE_INFO_KHR: u32 = 1_000_004_000;
    #[cfg(target_os = "windows")]
    const STYPE_WIN32_SURFACE_CREATE_INFO_KHR: u32 = 1_000_009_000;
    const STYPE_PHYSICAL_DEVICE_FEATURES_2: u32 = 1_000_059_000;
    const STYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR: u32 = 1_000_150_013;
    const STYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_FEATURES: u32 = 1_000_161_001;
    const STYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES: u32 = 1_000_207_000;
    const STYPE_SEMAPHORE_TYPE_CREATE_INFO: u32 = 1_000_207_002;
    pub(crate) const STYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO: u32 = 1_000_207_003;
    pub(crate) const STYPE_SEMAPHORE_WAIT_INFO: u32 = 1_000_207_004;
    const STYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES: u32 = 1_000_257_000;
    const STYPE_PHYSICAL_DEVICE_MESH_SHADER_FEATURES_EXT: u32 = 1_000_328_000;
    const STYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR: u32 = 1_000_348_013;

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

    fn open_vulkan_library() -> Hmodule {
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

    fn lookup_vulkan_entry(module: Hmodule) -> *mut c_void {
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

    fn close_vulkan_library(module: Hmodule) {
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

    type FnGetInstanceProcAddr =
        unsafe extern "system" fn(VkInstance, *const c_char) -> *mut c_void;
    type FnGetDeviceProcAddr = unsafe extern "system" fn(VkDevice, *const c_char) -> *mut c_void;

    #[repr(C)]
    struct VkApplicationInfo {
        s_type: u32,
        p_next: *const c_void,
        p_application_name: *const c_char,
        application_version: u32,
        p_engine_name: *const c_char,
        engine_version: u32,
        api_version: u32,
    }

    #[repr(C)]
    struct VkInstanceCreateInfo {
        s_type: u32,
        p_next: *const c_void,
        flags: u32,
        p_application_info: *const VkApplicationInfo,
        enabled_layer_count: u32,
        pp_enabled_layer_names: *const *const c_char,
        enabled_extension_count: u32,
        pp_enabled_extension_names: *const *const c_char,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct VkLayerProperties {
        layer_name: [u8; 256],
        spec_version: u32,
        implementation_version: u32,
        description: [u8; 256],
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct VkExtensionProperties {
        extension_name: [u8; 256],
        spec_version: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct VkPhysicalDeviceLimitsPrefix {
        u32_group_0: [u32; 11],
        buffer_image_granularity: u64,
        sparse_address_space_size: u64,
        u32_group_1: [u32; 51],
        f32_group_0: [f32; 2],
        max_viewports: u32,
        max_viewport_dimensions: [u32; 2],
        viewport_bounds_range: [f32; 2],
        viewport_sub_pixel_bits: u32,
        min_memory_map_alignment: usize,
        u64_alignments: [u64; 3],
        texel_offsets: [i32; 4],
        interp_offsets: [f32; 2],
        u32_group_2: [u32; 15],
        timestamp_compute_and_graphics: u32,
        timestamp_period: f32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct VkPhysicalDeviceHeader {
        api_version: u32,
        driver_version: u32,
        vendor_id: u32,
        device_id: u32,
        device_type: u32,
        device_name: [u8; 256],
        pipeline_cache_uuid: [u8; 16],
        limits_prefix: VkPhysicalDeviceLimitsPrefix,
        // Remaining `VkPhysicalDeviceLimits` + `SparseProperties` pad generously.
        padding_limits_and_sparse: [u8; 640],
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub(crate) struct VkExtent3D {
        pub(crate) width: u32,
        pub(crate) height: u32,
        pub(crate) depth: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct VkQueueFamilyProperties {
        queue_flags: u32,
        queue_count: u32,
        timestamp_valid_bits: u32,
        min_image_transfer_granularity: VkExtent3D,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct VkMemoryType {
        property_flags: u32,
        heap_index: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct VkMemoryHeap {
        size: u64,
        flags: u32,
        pad0: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    #[allow(clippy::struct_field_names)]
    struct VkPhysicalDeviceMemoryProperties {
        memory_type_count: u32,
        memory_types: [VkMemoryType; 32],
        memory_heap_count: u32,
        memory_heaps: [VkMemoryHeap; 16],
    }

    #[repr(C)]
    struct VkPhysicalDeviceTimelineSemaphoreFeatures {
        s_type: u32,
        p_next: *mut c_void,
        timeline_semaphore: u32,
    }

    #[repr(C)]
    struct VkPhysicalDeviceDescriptorIndexingFeatures {
        s_type: u32,
        p_next: *mut c_void,
        flags: [u32; 20],
    }

    #[repr(C)]
    struct VkPhysicalDeviceFeatures2 {
        s_type: u32,
        p_next: *mut c_void,
        features: [u32; 55],
    }

    #[repr(C)]
    struct VkPhysicalDeviceBufferDeviceAddressFeatures {
        s_type: u32,
        p_next: *mut c_void,
        buffer_device_address: u32,
        buffer_device_address_capture_replay: u32,
        buffer_device_address_multi_device: u32,
    }

    #[repr(C)]
    struct VkPhysicalDeviceAccelerationStructureFeaturesKHR {
        s_type: u32,
        p_next: *mut c_void,
        acceleration_structure: u32,
        acceleration_structure_capture_replay: u32,
        acceleration_structure_indirect_build: u32,
        acceleration_structure_host_commands: u32,
        descriptor_binding_acceleration_structure_update_after_bind: u32,
    }

    #[repr(C)]
    struct VkPhysicalDeviceRayQueryFeaturesKHR {
        s_type: u32,
        p_next: *mut c_void,
        ray_query: u32,
    }

    #[repr(C)]
    #[allow(clippy::struct_field_names)]
    struct VkPhysicalDeviceMeshShaderFeaturesEXT {
        s_type: u32,
        p_next: *mut c_void,
        task_shader: u32,
        mesh_shader: u32,
        multiview_mesh_shader: u32,
        primitive_fragment_shading_rate_mesh_shader: u32,
        mesh_shader_queries: u32,
    }

    #[repr(C)]
    struct VkDeviceQueueCreateInfo {
        s_type: u32,
        p_next: *const c_void,
        flags: u32,
        queue_family_index: u32,
        queue_count: u32,
        p_queue_priorities: *const f32,
    }

    #[repr(C)]
    struct VkDeviceCreateInfo {
        s_type: u32,
        p_next: *const c_void,
        flags: u32,
        queue_create_info_count: u32,
        p_queue_create_infos: *const VkDeviceQueueCreateInfo,
        enabled_layer_count: u32,
        pp_enabled_layer_names: *const *const c_char,
        enabled_extension_count: u32,
        pp_enabled_extension_names: *const *const c_char,
        p_enabled_features: *const c_void,
    }

    #[repr(C)]
    struct VkSemaphoreTypeCreateInfo {
        s_type: u32,
        p_next: *const c_void,
        semaphore_type: u32,
        initial_value: u64,
    }

    #[repr(C)]
    pub(crate) struct VkSemaphoreCreateInfo {
        pub(crate) s_type: u32,
        pub(crate) p_next: *const c_void,
        pub(crate) flags: u32,
    }

    #[repr(C)]
    struct VkFenceCreateInfo {
        s_type: u32,
        p_next: *const c_void,
        flags: u32,
    }

    #[repr(C)]
    pub(crate) struct VkSemaphoreWaitInfo {
        pub(crate) s_type: u32,
        pub(crate) p_next: *const c_void,
        pub(crate) flags: u32,
        pub(crate) semaphore_count: u32,
        pub(crate) p_semaphores: *const VkSemaphore,
        pub(crate) p_values: *const u64,
    }

    #[repr(C)]
    pub(crate) struct VkCommandPoolCreateInfo {
        pub(crate) s_type: u32,
        pub(crate) p_next: *const c_void,
        pub(crate) flags: u32,
        pub(crate) queue_family_index: u32,
    }

    #[repr(C)]
    pub(crate) struct VkCommandBufferAllocateInfo {
        pub(crate) s_type: u32,
        pub(crate) p_next: *const c_void,
        pub(crate) command_pool: VkCommandPool,
        pub(crate) level: u32,
        pub(crate) command_buffer_count: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub(crate) struct VkBufferCopy {
        pub(crate) src_offset: u64,
        pub(crate) dst_offset: u64,
        pub(crate) size: u64,
    }

    #[repr(C)]
    pub(crate) struct VkCommandBufferBeginInfo {
        pub(crate) s_type: u32,
        pub(crate) p_next: *const c_void,
        pub(crate) flags: u32,
        pub(crate) p_inheritance_info: *const c_void,
    }

    #[repr(C)]
    pub(crate) struct VkTimelineSemaphoreSubmitInfo {
        pub(crate) s_type: u32,
        pub(crate) p_next: *const c_void,
        pub(crate) wait_semaphore_value_count: u32,
        pub(crate) p_wait_semaphore_values: *const u64,
        pub(crate) signal_semaphore_value_count: u32,
        pub(crate) p_signal_semaphore_values: *const u64,
    }

    #[repr(C)]
    pub(crate) struct VkSubmitInfo {
        pub(crate) s_type: u32,
        pub(crate) p_next: *const c_void,
        pub(crate) wait_semaphore_count: u32,
        pub(crate) p_wait_semaphores: *const VkSemaphore,
        pub(crate) p_wait_dst_stage_mask: *const u32,
        pub(crate) command_buffer_count: u32,
        pub(crate) p_command_buffers: *const VkCommandBuffer,
        pub(crate) signal_semaphore_count: u32,
        pub(crate) p_signal_semaphores: *const VkSemaphore,
    }

    #[repr(C)]
    pub(crate) struct VkBufferCreateInfo {
        pub(crate) s_type: u32,
        pub(crate) p_next: *const c_void,
        pub(crate) flags: u32,
        pub(crate) size: u64,
        pub(crate) usage: u32,
        pub(crate) sharing_mode: u32,
        pub(crate) queue_family_index_count: u32,
        pub(crate) p_queue_family_indices: *const u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    pub(crate) struct VkMemoryRequirements {
        pub(crate) size: u64,
        pub(crate) alignment: u64,
        pub(crate) memory_type_bits: u32,
    }

    #[repr(C)]
    pub(crate) struct VkMemoryAllocateInfo {
        pub(crate) s_type: u32,
        pub(crate) p_next: *const c_void,
        pub(crate) allocation_size: u64,
        pub(crate) memory_type_index: u32,
    }

    #[repr(C)]
    pub(crate) struct VkShaderModuleCreateInfo {
        pub(crate) s_type: u32,
        pub(crate) p_next: *const c_void,
        pub(crate) flags: u32,
        pub(crate) code_size: usize,
        pub(crate) p_code: *const u32,
    }

    #[repr(C)]
    pub(crate) struct VkDescriptorSetLayoutBinding {
        pub(crate) binding: u32,
        pub(crate) descriptor_type: u32,
        pub(crate) descriptor_count: u32,
        pub(crate) stage_flags: u32,
        pub(crate) p_immutable_samplers: *const u64,
    }

    #[repr(C)]
    pub(crate) struct VkDescriptorSetLayoutCreateInfo {
        pub(crate) s_type: u32,
        pub(crate) p_next: *const c_void,
        pub(crate) flags: u32,
        pub(crate) binding_count: u32,
        pub(crate) p_bindings: *const VkDescriptorSetLayoutBinding,
    }

    #[repr(C)]
    pub(crate) struct VkPipelineLayoutCreateInfo {
        pub(crate) s_type: u32,
        pub(crate) p_next: *const c_void,
        pub(crate) flags: u32,
        pub(crate) set_layout_count: u32,
        pub(crate) p_set_layouts: *const VkDescriptorSetLayout,
        pub(crate) push_constant_range_count: u32,
        pub(crate) p_push_constant_ranges: *const c_void,
    }

    #[repr(C)]
    pub(crate) struct VkPipelineShaderStageCreateInfo {
        pub(crate) s_type: u32,
        pub(crate) p_next: *const c_void,
        pub(crate) flags: u32,
        pub(crate) stage: u32,
        pub(crate) module: VkShaderModule,
        pub(crate) p_name: *const c_char,
        pub(crate) p_specialization_info: *const c_void,
    }

    #[repr(C)]
    pub(crate) struct VkComputePipelineCreateInfo {
        pub(crate) s_type: u32,
        pub(crate) p_next: *const c_void,
        pub(crate) flags: u32,
        pub(crate) stage: VkPipelineShaderStageCreateInfo,
        pub(crate) layout: VkPipelineLayout,
        pub(crate) base_pipeline_handle: VkPipeline,
        pub(crate) base_pipeline_index: i32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub(crate) struct VkDescriptorPoolSize {
        pub(crate) ty: u32,
        pub(crate) descriptor_count: u32,
    }

    #[repr(C)]
    pub(crate) struct VkDescriptorPoolCreateInfo {
        pub(crate) s_type: u32,
        pub(crate) p_next: *const c_void,
        pub(crate) flags: u32,
        pub(crate) max_sets: u32,
        pub(crate) pool_size_count: u32,
        pub(crate) p_pool_sizes: *const VkDescriptorPoolSize,
    }

    #[repr(C)]
    pub(crate) struct VkDescriptorSetAllocateInfo {
        pub(crate) s_type: u32,
        pub(crate) p_next: *const c_void,
        pub(crate) descriptor_pool: VkDescriptorPool,
        pub(crate) descriptor_set_count: u32,
        pub(crate) p_set_layouts: *const VkDescriptorSetLayout,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub(crate) struct VkDescriptorBufferInfo {
        pub(crate) buffer: VkBuffer,
        pub(crate) offset: u64,
        pub(crate) range: u64,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub(crate) struct VkDescriptorImageInfo {
        pub(crate) sampler: VkSampler,
        pub(crate) image_view: VkImageView,
        pub(crate) image_layout: u32,
    }

    #[repr(C)]
    pub(crate) struct VkImageCreateInfo {
        pub(crate) s_type: u32,
        pub(crate) p_next: *const c_void,
        pub(crate) flags: u32,
        pub(crate) image_type: u32,
        pub(crate) format: u32,
        pub(crate) extent: VkExtent3D,
        pub(crate) mip_levels: u32,
        pub(crate) array_layers: u32,
        pub(crate) samples: u32,
        pub(crate) tiling: u32,
        pub(crate) usage: u32,
        pub(crate) sharing_mode: u32,
        pub(crate) queue_family_index_count: u32,
        pub(crate) p_queue_family_indices: *const u32,
        pub(crate) initial_layout: u32,
    }

    #[repr(C)]
    pub(crate) struct VkImageViewCreateInfo {
        pub(crate) s_type: u32,
        pub(crate) p_next: *const c_void,
        pub(crate) flags: u32,
        pub(crate) image: VkImage,
        pub(crate) view_type: u32,
        pub(crate) format: u32,
        pub(crate) components: [u32; 4],
        pub(crate) subresource_range: VkImageSubresourceRange,
    }

    #[repr(C)]
    pub(crate) struct VkSamplerCreateInfo {
        pub(crate) s_type: u32,
        pub(crate) p_next: *const c_void,
        pub(crate) flags: u32,
        pub(crate) mag_filter: u32,
        pub(crate) min_filter: u32,
        pub(crate) mipmap_mode: u32,
        pub(crate) address_mode_u: u32,
        pub(crate) address_mode_v: u32,
        pub(crate) address_mode_w: u32,
        pub(crate) mip_lod_bias: f32,
        pub(crate) anisotropy_enable: u32,
        pub(crate) max_anisotropy: f32,
        pub(crate) compare_enable: u32,
        pub(crate) compare_op: u32,
        pub(crate) min_lod: f32,
        pub(crate) max_lod: f32,
        pub(crate) border_color: u32,
        pub(crate) unnormalized_coordinates: u32,
    }

    #[repr(C)]
    pub(crate) struct VkMemoryBarrier {
        pub(crate) s_type: u32,
        pub(crate) p_next: *const c_void,
        pub(crate) src_access_mask: u32,
        pub(crate) dst_access_mask: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub(crate) struct VkWriteDescriptorSet {
        pub(crate) s_type: u32,
        pub(crate) p_next: *const c_void,
        pub(crate) dst_set: VkDescriptorSet,
        pub(crate) dst_binding: u32,
        pub(crate) dst_array_element: u32,
        pub(crate) descriptor_count: u32,
        pub(crate) descriptor_type: u32,
        pub(crate) p_image_info: *const c_void,
        pub(crate) p_buffer_info: *const VkDescriptorBufferInfo,
        pub(crate) p_texel_buffer_view: *const c_void,
    }

    #[cfg(target_os = "windows")]
    #[repr(C)]
    struct VkWin32SurfaceCreateInfoKHR {
        s_type: u32,
        p_next: *const c_void,
        flags: u32,
        hinstance: usize,
        hwnd: usize,
    }

    #[cfg(target_os = "linux")]
    #[repr(C)]
    struct VkXlibSurfaceCreateInfoKHR {
        s_type: u32,
        p_next: *const c_void,
        flags: u32,
        dpy: usize,
        window: usize,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    pub(crate) struct VkExtent2D {
        pub(crate) width: u32,
        pub(crate) height: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct VkSurfaceCapabilitiesKHR {
        min_image_count: u32,
        max_image_count: u32,
        current_extent: VkExtent2D,
        min_image_extent: VkExtent2D,
        max_image_extent: VkExtent2D,
        max_image_array_layers: u32,
        supported_transforms: u32,
        current_transform: u32,
        supported_composite_alpha: u32,
        supported_usage_flags: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct VkSurfaceFormatKHR {
        format: u32,
        color_space: u32,
    }

    #[repr(C)]
    struct VkSwapchainCreateInfoKHR {
        s_type: u32,
        p_next: *const c_void,
        flags: u32,
        surface: VkSurfaceKHR,
        min_image_count: u32,
        image_format: u32,
        image_color_space: u32,
        image_extent: VkExtent2D,
        image_array_layers: u32,
        image_usage: u32,
        image_sharing_mode: u32,
        queue_family_index_count: u32,
        p_queue_family_indices: *const u32,
        pre_transform: u32,
        composite_alpha: u32,
        present_mode: u32,
        clipped: u32,
        old_swapchain: VkSwapchainKHR,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub(crate) struct VkImageSubresourceRange {
        pub(crate) aspect_mask: u32,
        pub(crate) base_mip_level: u32,
        pub(crate) level_count: u32,
        pub(crate) base_array_layer: u32,
        pub(crate) layer_count: u32,
    }

    #[repr(C)]
    pub(crate) struct VkImageMemoryBarrier {
        pub(crate) s_type: u32,
        pub(crate) p_next: *const c_void,
        pub(crate) src_access_mask: u32,
        pub(crate) dst_access_mask: u32,
        pub(crate) old_layout: u32,
        pub(crate) new_layout: u32,
        pub(crate) src_queue_family_index: u32,
        pub(crate) dst_queue_family_index: u32,
        pub(crate) image: VkImage,
        pub(crate) subresource_range: VkImageSubresourceRange,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct VkClearColorValue {
        float32: [f32; 4],
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub(crate) struct VkImageBlit {
        pub(crate) src_subresource: crate::vk_rt::VkImageSubresourceLayers,
        pub(crate) src_offsets: [crate::vk_rt::VkOffset3D; 2],
        pub(crate) dst_subresource: crate::vk_rt::VkImageSubresourceLayers,
        pub(crate) dst_offsets: [crate::vk_rt::VkOffset3D; 2],
    }

    #[repr(C)]
    pub(crate) struct VkPresentInfoKHR {
        pub(crate) s_type: u32,
        pub(crate) p_next: *const c_void,
        pub(crate) wait_semaphore_count: u32,
        pub(crate) p_wait_semaphores: *const VkSemaphore,
        pub(crate) swapchain_count: u32,
        pub(crate) p_swapchains: *const VkSwapchainKHR,
        pub(crate) p_image_indices: *const u32,
        pub(crate) p_results: *mut VkResult,
    }

    pub(crate) struct VkInstanceFns {
        pub(crate) destroy_instance: unsafe extern "system" fn(VkInstance, *const c_void),
        enumerate_physical_devices:
            unsafe extern "system" fn(VkInstance, *mut u32, *mut VkPhysicalDevice) -> VkResult,
        get_physical_device_properties:
            unsafe extern "system" fn(VkPhysicalDevice, *mut VkPhysicalDeviceHeader),
        get_physical_device_features:
            Option<unsafe extern "system" fn(VkPhysicalDevice, *mut [u32; 55])>,
        get_physical_device_features2:
            Option<unsafe extern "system" fn(VkPhysicalDevice, *mut VkPhysicalDeviceFeatures2)>,
        get_physical_device_memory_properties:
            unsafe extern "system" fn(VkPhysicalDevice, *mut VkPhysicalDeviceMemoryProperties),
        get_physical_device_queue_family_properties:
            unsafe extern "system" fn(VkPhysicalDevice, *mut u32, *mut VkQueueFamilyProperties),
        enumerate_device_extension_properties: unsafe extern "system" fn(
            VkPhysicalDevice,
            *const c_char,
            *mut u32,
            *mut VkExtensionProperties,
        ) -> VkResult,
        create_device: unsafe extern "system" fn(
            VkPhysicalDevice,
            *const VkDeviceCreateInfo,
            *const c_void,
            *mut VkDevice,
        ) -> VkResult,
        pub(crate) get_device_proc_addr: FnGetDeviceProcAddr,
        #[cfg(target_os = "windows")]
        create_win32_surface_khr: Option<
            unsafe extern "system" fn(
                VkInstance,
                *const VkWin32SurfaceCreateInfoKHR,
                *const c_void,
                *mut VkSurfaceKHR,
            ) -> VkResult,
        >,
        #[cfg(target_os = "linux")]
        create_xlib_surface_khr: Option<
            unsafe extern "system" fn(
                VkInstance,
                *const VkXlibSurfaceCreateInfoKHR,
                *const c_void,
                *mut VkSurfaceKHR,
            ) -> VkResult,
        >,
        destroy_surface_khr:
            Option<unsafe extern "system" fn(VkInstance, VkSurfaceKHR, *const c_void)>,
        get_surface_support_khr: Option<
            unsafe extern "system" fn(VkPhysicalDevice, u32, VkSurfaceKHR, *mut u32) -> VkResult,
        >,
        get_surface_capabilities_khr: Option<
            unsafe extern "system" fn(
                VkPhysicalDevice,
                VkSurfaceKHR,
                *mut VkSurfaceCapabilitiesKHR,
            ) -> VkResult,
        >,
        get_surface_formats_khr: Option<
            unsafe extern "system" fn(
                VkPhysicalDevice,
                VkSurfaceKHR,
                *mut u32,
                *mut VkSurfaceFormatKHR,
            ) -> VkResult,
        >,
        get_surface_present_modes_khr: Option<
            unsafe extern "system" fn(
                VkPhysicalDevice,
                VkSurfaceKHR,
                *mut u32,
                *mut u32,
            ) -> VkResult,
        >,
    }

    pub(crate) struct VkDeviceFns {
        pub(crate) destroy_device: unsafe extern "system" fn(VkDevice, *const c_void),
        get_device_queue: unsafe extern "system" fn(VkDevice, u32, u32, *mut VkQueue),
        pub(crate) device_wait_idle: unsafe extern "system" fn(VkDevice) -> VkResult,
        pub(crate) create_semaphore: unsafe extern "system" fn(
            VkDevice,
            *const VkSemaphoreCreateInfo,
            *const c_void,
            *mut VkSemaphore,
        ) -> VkResult,
        pub(crate) destroy_semaphore:
            unsafe extern "system" fn(VkDevice, VkSemaphore, *const c_void),
        pub(crate) wait_semaphores:
            unsafe extern "system" fn(VkDevice, *const VkSemaphoreWaitInfo, u64) -> VkResult,
        create_fence: unsafe extern "system" fn(
            VkDevice,
            *const VkFenceCreateInfo,
            *const c_void,
            *mut VkFence,
        ) -> VkResult,
        destroy_fence: unsafe extern "system" fn(VkDevice, VkFence, *const c_void),
        pub(crate) wait_for_fences:
            unsafe extern "system" fn(VkDevice, u32, *const VkFence, u32, u64) -> VkResult,
        pub(crate) reset_fences:
            unsafe extern "system" fn(VkDevice, u32, *const VkFence) -> VkResult,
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
        pub(crate) destroy_image_view:
            unsafe extern "system" fn(VkDevice, VkImageView, *const c_void),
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
        pub(crate) update_descriptor_sets: unsafe extern "system" fn(
            VkDevice,
            u32,
            *const VkWriteDescriptorSet,
            u32,
            *const c_void,
        ),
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
        cmd_clear_color_image: unsafe extern "system" fn(
            VkCommandBuffer,
            VkImage,
            u32,
            *const VkClearColorValue,
            u32,
            *const VkImageSubresourceRange,
        ),
        pub(crate) cmd_copy_buffer: unsafe extern "system" fn(
            VkCommandBuffer,
            VkBuffer,
            VkBuffer,
            u32,
            *const VkBufferCopy,
        ),
        pub(crate) cmd_fill_buffer:
            unsafe extern "system" fn(VkCommandBuffer, VkBuffer, u64, u64, u32),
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
        pub(crate) destroy_query_pool:
            unsafe extern "system" fn(VkDevice, VkQueryPool, *const c_void),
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
        create_swapchain_khr: Option<
            unsafe extern "system" fn(
                VkDevice,
                *const VkSwapchainCreateInfoKHR,
                *const c_void,
                *mut VkSwapchainKHR,
            ) -> VkResult,
        >,
        destroy_swapchain_khr:
            Option<unsafe extern "system" fn(VkDevice, VkSwapchainKHR, *const c_void)>,
        get_swapchain_images_khr: Option<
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

    #[repr(C)]
    pub(crate) struct VkQueryPoolCreateInfo {
        pub(crate) s_type: u32,
        pub(crate) p_next: *const c_void,
        pub(crate) flags: u32,
        pub(crate) query_type: u32,
        pub(crate) query_count: u32,
        pub(crate) pipeline_statistics: u32,
    }

    pub(crate) struct SwapchainState {
        surface: VkSurfaceKHR,
        pub(crate) swapchain: VkSwapchainKHR,
        pub(crate) images: Vec<VkImage>,
        pub(crate) image_format: u32,
        pub(crate) extent: VkExtent2D,
        pub(crate) acquire_fence: VkFence,
        pub(crate) render_done_semaphores: Vec<VkSemaphore>,
        present_sem_cursor: std::sync::atomic::AtomicUsize,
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

    const VK_SLAB_BLOCK_BYTES: u64 = 64 * 1024 * 1024;
    const VK_SLAB_MAX_SUBALLOC_BYTES: u64 = 32 * 1024 * 1024;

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

    struct VkMemorySlab {
        memory: VkDeviceMemory,
        memory_type_index: u32,
        bda: bool,
        host_visible: bool,
        is_image: bool,
        host_mapped: usize,
        allocator: monorok_rhi::GpuHeapSubAllocator,
        live_allocs: usize,
    }

    #[derive(Default)]
    struct VkSlabPool {
        slabs: Vec<VkMemorySlab>,
    }

    pub(crate) const ASYNC_QUEUE_SLOTS: usize = 2;

    struct VkAsyncQueueState {
        queue: VkQueue,
        #[allow(dead_code)]
        queue_family_index: u32,
        is_dedicated: bool,
        command_pools: [VkCommandPool; ASYNC_QUEUE_SLOTS],
        command_buffers: [VkCommandBuffer; ASYNC_QUEUE_SLOTS],
        slot_timelines: [u64; ASYNC_QUEUE_SLOTS],
        next_slot: usize,
        timeline_semaphore: VkSemaphore,
        last_signaled: u64,
    }

    unsafe fn create_async_queue_state(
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

    unsafe fn destroy_async_queue_state(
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

    fn cstr_from_bytes(buf: &[u8]) -> String {
        let nul_pos = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
        String::from_utf8_lossy(&buf[..nul_pos]).into_owned()
    }

    unsafe fn load_inst_fn<F: Copy>(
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
        #[allow(clippy::too_many_lines)]
        pub(crate) fn try_connect(enable_validation: bool) -> Option<Self> {
            type FnEnumLayers =
                unsafe extern "system" fn(*mut u32, *mut VkLayerProperties) -> VkResult;
            type FnEnumInstExts = unsafe extern "system" fn(
                *const c_char,
                *mut u32,
                *mut VkExtensionProperties,
            ) -> VkResult;
            type FnCreateInst = unsafe extern "system" fn(
                *const VkInstanceCreateInfo,
                *const c_void,
                *mut VkInstance,
            ) -> VkResult;

            let module = open_vulkan_library();
            if module == 0 {
                return None;
            }

            let gipa_ptr = lookup_vulkan_entry(module);
            if gipa_ptr.is_null() {
                close_vulkan_library(module);
                return None;
            }
            // SAFETY: `vkGetInstanceProcAddr` matches `FnGetInstanceProcAddr`.
            let gipa: FnGetInstanceProcAddr =
                unsafe { transmute_copy::<*mut c_void, FnGetInstanceProcAddr>(&gipa_ptr) };

            // SAFETY: Global Vulkan commands queried with `instance == 0`.
            let (enum_layers, enum_inst_exts, create_inst) = unsafe {
                let Some(f1) =
                    load_inst_fn::<FnEnumLayers>(gipa, 0, c"vkEnumerateInstanceLayerProperties")
                else {
                    close_vulkan_library(module);
                    return None;
                };
                let Some(f2) = load_inst_fn::<FnEnumInstExts>(
                    gipa,
                    0,
                    c"vkEnumerateInstanceExtensionProperties",
                ) else {
                    close_vulkan_library(module);
                    return None;
                };
                let Some(f3) = load_inst_fn::<FnCreateInst>(gipa, 0, c"vkCreateInstance") else {
                    close_vulkan_library(module);
                    return None;
                };
                (f1, f2, f3)
            };

            let mut layer_count = 0u32;
            // SAFETY: Queries available instance layer count.
            unsafe {
                let _ = enum_layers(addr_of_mut!(layer_count), null_mut());
            }
            // SAFETY: Zero-initialized `VkLayerProperties` array is POD.
            let mut layers: Vec<VkLayerProperties> =
                vec![unsafe { zeroed() }; layer_count as usize];
            if layer_count > 0 {
                // SAFETY: `layers` has `layer_count` capacity.
                unsafe {
                    let _ = enum_layers(addr_of_mut!(layer_count), layers.as_mut_ptr());
                }
            }
            let has_khronos_validation = enable_validation
                && layers
                    .iter()
                    .any(|l| cstr_from_bytes(&l.layer_name) == "VK_LAYER_KHRONOS_validation");

            let mut ext_count = 0u32;
            // SAFETY: Queries available instance extension count.
            unsafe {
                let _ = enum_inst_exts(null(), addr_of_mut!(ext_count), null_mut());
            }
            // SAFETY: Zero-initialized `VkExtensionProperties` array is POD.
            let mut inst_exts: Vec<VkExtensionProperties> =
                vec![unsafe { zeroed() }; ext_count as usize];
            if ext_count > 0 {
                // SAFETY: `inst_exts` has `ext_count` capacity.
                unsafe {
                    let _ = enum_inst_exts(null(), addr_of_mut!(ext_count), inst_exts.as_mut_ptr());
                }
            }
            let has_win32_surface = cfg!(target_os = "windows")
                && inst_exts
                    .iter()
                    .any(|e| cstr_from_bytes(&e.extension_name) == "VK_KHR_win32_surface");
            let has_xlib_surface = cfg!(target_os = "linux")
                && inst_exts
                    .iter()
                    .any(|e| cstr_from_bytes(&e.extension_name) == "VK_KHR_xlib_surface");
            let has_any_surface = has_win32_surface || has_xlib_surface;

            let mut enabled_layers: Vec<*const c_char> = Vec::new();
            if has_khronos_validation {
                enabled_layers.push(c"VK_LAYER_KHRONOS_validation".as_ptr());
            }
            let mut enabled_inst_exts: Vec<*const c_char> = Vec::new();
            if has_any_surface {
                enabled_inst_exts.push(c"VK_KHR_surface".as_ptr());
            }
            if has_win32_surface {
                enabled_inst_exts.push(c"VK_KHR_win32_surface".as_ptr());
            }
            if has_xlib_surface {
                enabled_inst_exts.push(c"VK_KHR_xlib_surface".as_ptr());
            }

            let app_info = VkApplicationInfo {
                s_type: STYPE_APPLICATION_INFO,
                p_next: null(),
                p_application_name: c"Monorok".as_ptr(),
                application_version: 1,
                p_engine_name: c"Monorok Engine".as_ptr(),
                engine_version: 2,
                api_version: VK_API_VERSION_1_3,
            };
            let inst_ci = VkInstanceCreateInfo {
                s_type: STYPE_INSTANCE_CREATE_INFO,
                p_next: null(),
                flags: 0,
                p_application_info: addr_of!(app_info),
                enabled_layer_count: enabled_layers.len() as u32,
                pp_enabled_layer_names: if enabled_layers.is_empty() {
                    null()
                } else {
                    enabled_layers.as_ptr()
                },
                enabled_extension_count: enabled_inst_exts.len() as u32,
                pp_enabled_extension_names: if enabled_inst_exts.is_empty() {
                    null()
                } else {
                    enabled_inst_exts.as_ptr()
                },
            };

            let mut instance: VkInstance = 0;
            // SAFETY: `inst_ci` and referenced arrays outlive `vkCreateInstance`.
            if unsafe { create_inst(addr_of!(inst_ci), null(), addr_of_mut!(instance)) }
                != VK_SUCCESS
                || instance == 0
            {
                close_vulkan_library(module);
                return None;
            }

            // SAFETY: `instance` was just created by `vkCreateInstance`.
            let inst_fns = unsafe {
                Self::load_instance_fns(
                    gipa,
                    instance,
                    has_any_surface,
                    has_win32_surface,
                    has_xlib_surface,
                )
            };
            let Some(inst_fns) = inst_fns else {
                close_vulkan_library(module);
                return None;
            };

            Self::init_device_and_queues(module, instance, inst_fns, has_khronos_validation)
        }

        unsafe fn load_instance_fns(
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
                        .then(|| {
                            load_inst_fn(gipa, inst, c"vkGetPhysicalDeviceSurfaceCapabilitiesKHR")
                        })
                        .flatten(),
                    get_surface_formats_khr: has_any_surface
                        .then(|| load_inst_fn(gipa, inst, c"vkGetPhysicalDeviceSurfaceFormatsKHR"))
                        .flatten(),
                    get_surface_present_modes_khr: has_any_surface
                        .then(|| {
                            load_inst_fn(gipa, inst, c"vkGetPhysicalDeviceSurfacePresentModesKHR")
                        })
                        .flatten(),
                })
            }
        }

        #[allow(clippy::too_many_lines)]
        fn init_device_and_queues(
            module: Hmodule,
            instance: VkInstance,
            inst_fns: VkInstanceFns,
            validation_enabled: bool,
        ) -> Option<Self> {
            let mut gpu_count = 0u32;
            // SAFETY: Queries physical GPU count from valid `instance`.
            if unsafe {
                (inst_fns.enumerate_physical_devices)(instance, addr_of_mut!(gpu_count), null_mut())
            } != VK_SUCCESS
                || gpu_count == 0
            {
                // SAFETY: Cleans up `instance` and unloads Vulkan library.
                unsafe {
                    (inst_fns.destroy_instance)(instance, null());
                }
                close_vulkan_library(module);
                return None;
            }

            let mut gpus = vec![0usize; gpu_count as usize];
            // SAFETY: `gpus` has `gpu_count` slots.
            unsafe {
                let _ = (inst_fns.enumerate_physical_devices)(
                    instance,
                    addr_of_mut!(gpu_count),
                    gpus.as_mut_ptr(),
                );
            }

            let mut chosen_gpu = gpus[0];
            // SAFETY: POD zero init for `VkPhysicalDeviceHeader`.
            let mut chosen_props: VkPhysicalDeviceHeader = unsafe { zeroed() };
            for &gpu in &gpus {
                // SAFETY: POD zero init.
                let mut p: VkPhysicalDeviceHeader = unsafe { zeroed() };
                // SAFETY: Queries physical device properties.
                unsafe {
                    (inst_fns.get_physical_device_properties)(gpu, addr_of_mut!(p));
                }
                if chosen_props.api_version == 0
                    || p.device_type == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU
                {
                    chosen_gpu = gpu;
                    chosen_props = p;
                    if p.device_type == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU {
                        break;
                    }
                }
            }

            let adapter_name = cstr_from_bytes(&chosen_props.device_name);

            let mut dev_ext_count = 0u32;
            // SAFETY: Queries device extension count.
            unsafe {
                let _ = (inst_fns.enumerate_device_extension_properties)(
                    chosen_gpu,
                    null(),
                    addr_of_mut!(dev_ext_count),
                    null_mut(),
                );
            }
            // SAFETY: POD zero init.
            let mut dev_exts: Vec<VkExtensionProperties> =
                vec![unsafe { zeroed() }; dev_ext_count as usize];
            if dev_ext_count > 0 {
                // SAFETY: `dev_exts` has `dev_ext_count` capacity.
                unsafe {
                    let _ = (inst_fns.enumerate_device_extension_properties)(
                        chosen_gpu,
                        null(),
                        addr_of_mut!(dev_ext_count),
                        dev_exts.as_mut_ptr(),
                    );
                }
            }

            let has_ext = |target: &str| {
                dev_exts
                    .iter()
                    .any(|e| cstr_from_bytes(&e.extension_name) == target)
            };
            let has_swapchain_ext = has_ext("VK_KHR_swapchain");
            let has_hw_rt = has_ext("VK_KHR_deferred_host_operations")
                && has_ext("VK_KHR_acceleration_structure")
                && has_ext("VK_KHR_ray_query");

            let mut qf_count = 0u32;
            // SAFETY: Queries queue family count.
            unsafe {
                (inst_fns.get_physical_device_queue_family_properties)(
                    chosen_gpu,
                    addr_of_mut!(qf_count),
                    null_mut(),
                );
            }
            // SAFETY: POD zero init.
            let mut qfs: Vec<VkQueueFamilyProperties> =
                vec![unsafe { zeroed() }; qf_count as usize];
            if qf_count > 0 {
                // SAFETY: `qfs` has `qf_count` capacity.
                unsafe {
                    (inst_fns.get_physical_device_queue_family_properties)(
                        chosen_gpu,
                        addr_of_mut!(qf_count),
                        qfs.as_mut_ptr(),
                    );
                }
            }

            let queue_family_index = qfs
                .iter()
                .position(|q| {
                    (q.queue_flags & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT))
                        == (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)
                })
                .or_else(|| {
                    qfs.iter()
                        .position(|q| (q.queue_flags & VK_QUEUE_COMPUTE_BIT) != 0)
                })? as u32;

            let async_compute_queue_family = qfs
                .iter()
                .enumerate()
                .find(|&(idx, q)| {
                    idx as u32 != queue_family_index
                        && q.queue_count > 0
                        && (q.queue_flags & VK_QUEUE_COMPUTE_BIT) != 0
                        && (q.queue_flags & VK_QUEUE_GRAPHICS_BIT) == 0
                })
                .map(|(idx, _)| idx as u32);

            let transfer_queue_family = qfs
                .iter()
                .enumerate()
                .find(|&(idx, q)| {
                    let fam = idx as u32;
                    fam != queue_family_index
                        && Some(fam) != async_compute_queue_family
                        && q.queue_count > 0
                        && (q.queue_flags & VK_QUEUE_TRANSFER_BIT) != 0
                        && (q.queue_flags & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) == 0
                })
                .or_else(|| {
                    qfs.iter().enumerate().find(|&(idx, q)| {
                        let fam = idx as u32;
                        fam != queue_family_index
                            && Some(fam) != async_compute_queue_family
                            && q.queue_count > 0
                            && (q.queue_flags & VK_QUEUE_TRANSFER_BIT) != 0
                    })
                })
                .map(|(idx, _)| idx as u32);

            let capabilities = DeviceCapabilities {
                mesh_shaders: has_ext("VK_EXT_mesh_shader"),
                hardware_ray_tracing: has_ext("VK_KHR_ray_query")
                    || has_ext("VK_KHR_ray_tracing_pipeline"),
                variable_rate_shading: has_ext("VK_KHR_fragment_shading_rate"),
                bindless_descriptors: chosen_props.api_version >= ((1 << 22) | (2 << 12)),
                async_compute: async_compute_queue_family.is_some() || qfs.len() > 1,
                hdr_display: has_swapchain_ext,
                timestamp_queries: qfs[queue_family_index as usize].timestamp_valid_bits > 0,
            };

            // SAFETY: POD zero init.
            let mut mem_props: VkPhysicalDeviceMemoryProperties = unsafe { zeroed() };
            // SAFETY: Queries memory heaps and types.
            unsafe {
                (inst_fns.get_physical_device_memory_properties)(
                    chosen_gpu,
                    addr_of_mut!(mem_props),
                );
            }

            let priority = 1.0_f32;
            let mut queue_cis = vec![VkDeviceQueueCreateInfo {
                s_type: STYPE_DEVICE_QUEUE_CREATE_INFO,
                p_next: null(),
                flags: 0,
                queue_family_index,
                queue_count: 1,
                p_queue_priorities: addr_of!(priority),
            }];
            if let Some(ac_fam) = async_compute_queue_family {
                queue_cis.push(VkDeviceQueueCreateInfo {
                    s_type: STYPE_DEVICE_QUEUE_CREATE_INFO,
                    p_next: null(),
                    flags: 0,
                    queue_family_index: ac_fam,
                    queue_count: 1,
                    p_queue_priorities: addr_of!(priority),
                });
            }
            if let Some(tx_fam) = transfer_queue_family {
                queue_cis.push(VkDeviceQueueCreateInfo {
                    s_type: STYPE_DEVICE_QUEUE_CREATE_INFO,
                    p_next: null(),
                    flags: 0,
                    queue_family_index: tx_fam,
                    queue_count: 1,
                    p_queue_priorities: addr_of!(priority),
                });
            }
            // Query optional Vulkan 1.2+ / KHR / EXT feature chains via `vkGetPhysicalDeviceFeatures2`
            // BEFORE enabling any optional feature bit on `VkDeviceCreateInfo`.
            let mut queried_mesh = VkPhysicalDeviceMeshShaderFeaturesEXT {
                s_type: STYPE_PHYSICAL_DEVICE_MESH_SHADER_FEATURES_EXT,
                p_next: null_mut(),
                task_shader: 0,
                mesh_shader: 0,
                multiview_mesh_shader: 0,
                primitive_fragment_shading_rate_mesh_shader: 0,
                mesh_shader_queries: 0,
            };
            let mut queried_rq = VkPhysicalDeviceRayQueryFeaturesKHR {
                s_type: STYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR,
                p_next: if capabilities.mesh_shaders {
                    addr_of_mut!(queried_mesh).cast::<c_void>()
                } else {
                    null_mut()
                },
                ray_query: 0,
            };
            let mut queried_as = VkPhysicalDeviceAccelerationStructureFeaturesKHR {
                s_type: STYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR,
                p_next: addr_of_mut!(queried_rq).cast::<c_void>(),
                acceleration_structure: 0,
                acceleration_structure_capture_replay: 0,
                acceleration_structure_indirect_build: 0,
                acceleration_structure_host_commands: 0,
                descriptor_binding_acceleration_structure_update_after_bind: 0,
            };
            let mut queried_bda = VkPhysicalDeviceBufferDeviceAddressFeatures {
                s_type: STYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES,
                p_next: addr_of_mut!(queried_as).cast::<c_void>(),
                buffer_device_address: 0,
                buffer_device_address_capture_replay: 0,
                buffer_device_address_multi_device: 0,
            };
            let mut queried_desc_indexing = VkPhysicalDeviceDescriptorIndexingFeatures {
                s_type: STYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_FEATURES,
                p_next: if has_hw_rt {
                    addr_of_mut!(queried_bda).cast::<c_void>()
                } else if capabilities.mesh_shaders {
                    addr_of_mut!(queried_mesh).cast::<c_void>()
                } else {
                    null_mut()
                },
                flags: [0; 20],
            };
            let mut queried_timeline = VkPhysicalDeviceTimelineSemaphoreFeatures {
                s_type: STYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES,
                p_next: addr_of_mut!(queried_desc_indexing).cast::<c_void>(),
                timeline_semaphore: 0,
            };
            if let Some(get_feats2) = inst_fns.get_physical_device_features2 {
                let mut f2 = VkPhysicalDeviceFeatures2 {
                    s_type: STYPE_PHYSICAL_DEVICE_FEATURES_2,
                    p_next: addr_of_mut!(queried_timeline).cast::<c_void>(),
                    features: [0; 55],
                };
                // SAFETY: Queries Vulkan 1.2+ core & extension feature support before enabling them.
                unsafe {
                    get_feats2(chosen_gpu, addr_of_mut!(f2));
                }
            } else {
                queried_timeline.timeline_semaphore = 1;
            }
            let has_hw_rt = has_hw_rt
                && queried_bda.buffer_device_address != 0
                && queried_as.acceleration_structure != 0
                && queried_rq.ray_query != 0;
            let has_mesh_shader = capabilities.mesh_shaders && queried_mesh.mesh_shader != 0;
            let mut capabilities = capabilities;
            capabilities.hardware_ray_tracing = has_hw_rt;
            capabilities.mesh_shaders = has_mesh_shader;

            let mut mesh_features = VkPhysicalDeviceMeshShaderFeaturesEXT {
                s_type: STYPE_PHYSICAL_DEVICE_MESH_SHADER_FEATURES_EXT,
                p_next: null_mut(),
                task_shader: u32::from(queried_mesh.task_shader != 0),
                mesh_shader: 1,
                multiview_mesh_shader: 0,
                primitive_fragment_shading_rate_mesh_shader: 0,
                mesh_shader_queries: 0,
            };
            let mut rq_features = VkPhysicalDeviceRayQueryFeaturesKHR {
                s_type: STYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR,
                p_next: if has_mesh_shader {
                    addr_of_mut!(mesh_features).cast::<c_void>()
                } else {
                    null_mut()
                },
                ray_query: 1,
            };
            let mut as_features = VkPhysicalDeviceAccelerationStructureFeaturesKHR {
                s_type: STYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR,
                p_next: addr_of_mut!(rq_features).cast::<c_void>(),
                acceleration_structure: 1,
                acceleration_structure_capture_replay: 0,
                acceleration_structure_indirect_build: 0,
                acceleration_structure_host_commands: 0,
                descriptor_binding_acceleration_structure_update_after_bind: 0,
            };
            let mut bda_features = VkPhysicalDeviceBufferDeviceAddressFeatures {
                s_type: STYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES,
                p_next: addr_of_mut!(as_features).cast::<c_void>(),
                buffer_device_address: 1,
                buffer_device_address_capture_replay: 0,
                buffer_device_address_multi_device: 0,
            };
            let nonuniform_sampled_indexing = queried_desc_indexing.flags[4] != 0;
            let mut enabled_desc_indexing = VkPhysicalDeviceDescriptorIndexingFeatures {
                s_type: STYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_FEATURES,
                p_next: if has_hw_rt {
                    addr_of_mut!(bda_features).cast::<c_void>()
                } else if has_mesh_shader {
                    addr_of_mut!(mesh_features).cast::<c_void>()
                } else {
                    null_mut()
                },
                flags: [0; 20],
            };
            if nonuniform_sampled_indexing {
                enabled_desc_indexing.flags[4] = 1;
            }
            if queried_desc_indexing.flags[19] != 0 {
                enabled_desc_indexing.flags[19] = 1;
            }
            let timeline_features = VkPhysicalDeviceTimelineSemaphoreFeatures {
                s_type: STYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES,
                p_next: if nonuniform_sampled_indexing {
                    addr_of_mut!(enabled_desc_indexing).cast::<c_void>()
                } else if has_hw_rt {
                    addr_of_mut!(bda_features).cast::<c_void>()
                } else if has_mesh_shader {
                    addr_of_mut!(mesh_features).cast::<c_void>()
                } else {
                    null_mut()
                },
                timeline_semaphore: u32::from(queried_timeline.timeline_semaphore != 0),
            };

            let mut enabled_dev_exts: Vec<*const c_char> = Vec::new();
            if has_swapchain_ext {
                enabled_dev_exts.push(c"VK_KHR_swapchain".as_ptr());
            }
            if has_hw_rt {
                enabled_dev_exts.push(c"VK_KHR_deferred_host_operations".as_ptr());
                enabled_dev_exts.push(c"VK_KHR_acceleration_structure".as_ptr());
                enabled_dev_exts.push(c"VK_KHR_ray_query".as_ptr());
            }
            if has_mesh_shader {
                enabled_dev_exts.push(c"VK_EXT_mesh_shader".as_ptr());
            }

            let mut supported_features = [0u32; 55];
            if let Some(get_feats) = inst_fns.get_physical_device_features {
                // SAFETY: `VkPhysicalDeviceFeatures` is a standard 55-`VkBool32` (`220`-byte) POD struct.
                unsafe {
                    get_feats(chosen_gpu, addr_of_mut!(supported_features));
                }
            }
            // Indices in `VkPhysicalDeviceFeatures`:
            // `19` = `samplerAnisotropy`, `22` = `textureCompressionBC`, `34` = `shaderSampledImageArrayDynamicIndexing`.
            let sampler_anisotropy = supported_features[19] != 0;
            let texture_compression_bc = supported_features[22] != 0;
            let dynamic_sampled_indexing = supported_features[34] != 0;
            let mut enabled_features = [0u32; 55];
            if sampler_anisotropy {
                enabled_features[19] = 1;
            }
            if texture_compression_bc {
                enabled_features[22] = 1;
            }
            if dynamic_sampled_indexing {
                enabled_features[34] = 1;
            }
            let any_core_feature =
                sampler_anisotropy || texture_compression_bc || dynamic_sampled_indexing;

            let dev_ci = VkDeviceCreateInfo {
                s_type: STYPE_DEVICE_CREATE_INFO,
                p_next: addr_of!(timeline_features).cast::<c_void>(),
                flags: 0,
                queue_create_info_count: queue_cis.len() as u32,
                p_queue_create_infos: queue_cis.as_ptr(),
                enabled_layer_count: 0,
                pp_enabled_layer_names: null(),
                enabled_extension_count: enabled_dev_exts.len() as u32,
                pp_enabled_extension_names: if enabled_dev_exts.is_empty() {
                    null()
                } else {
                    enabled_dev_exts.as_ptr()
                },
                p_enabled_features: if any_core_feature {
                    addr_of!(enabled_features).cast::<c_void>()
                } else {
                    null()
                },
            };

            let mut device: VkDevice = 0;
            // SAFETY: Creates logical `VkDevice` with timeline semaphores enabled.
            if unsafe {
                (inst_fns.create_device)(chosen_gpu, addr_of!(dev_ci), null(), addr_of_mut!(device))
            } != VK_SUCCESS
                || device == 0
            {
                // SAFETY: Destroys `instance` and unloads Vulkan library.
                unsafe {
                    (inst_fns.destroy_instance)(instance, null());
                }
                close_vulkan_library(module);
                return None;
            }

            // SAFETY: `device` was just created by `vkCreateDevice`.
            let dev_fns = unsafe {
                Self::load_device_fns(
                    inst_fns.get_device_proc_addr,
                    device,
                    has_swapchain_ext,
                    has_mesh_shader,
                )
            };
            let Some(dev_fns) = dev_fns else {
                // SAFETY: Cleans up `instance` and Vulkan library.
                unsafe {
                    (inst_fns.destroy_instance)(instance, null());
                }
                close_vulkan_library(module);
                return None;
            };

            let mut queue: VkQueue = 0;
            // SAFETY: Retrieves queue 0 from `queue_family_index`.
            unsafe {
                (dev_fns.get_device_queue)(device, queue_family_index, 0, addr_of_mut!(queue));
            }
            let async_compute_queue = async_compute_queue_family.and_then(|fam| {
                let mut q: VkQueue = 0;
                // SAFETY: `fam` was enabled in `queue_cis` with `queue_count = 1`.
                unsafe {
                    (dev_fns.get_device_queue)(device, fam, 0, addr_of_mut!(q));
                }
                (q != 0).then_some(q)
            });
            let transfer_queue = transfer_queue_family.and_then(|fam| {
                let mut q: VkQueue = 0;
                // SAFETY: `fam` was enabled in `queue_cis` with `queue_count = 1`.
                unsafe {
                    (dev_fns.get_device_queue)(device, fam, 0, addr_of_mut!(q));
                }
                (q != 0).then_some(q)
            });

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
            // SAFETY: Creates hardware timeline semaphore.
            if unsafe {
                (dev_fns.create_semaphore)(
                    device,
                    addr_of!(sem_ci),
                    null(),
                    addr_of_mut!(timeline_semaphore),
                )
            } != VK_SUCCESS
            {
                // SAFETY: Destroys device/instance/module on failure.
                unsafe {
                    (dev_fns.destroy_device)(device, null());
                    (inst_fns.destroy_instance)(instance, null());
                }
                close_vulkan_library(module);
                return None;
            }

            let pool_ci = VkCommandPoolCreateInfo {
                s_type: STYPE_COMMAND_POOL_CREATE_INFO,
                p_next: null(),
                flags: VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
                queue_family_index,
            };
            let mut command_pool: VkCommandPool = 0;
            // SAFETY: Creates resettable command pool and cleans up on failure.
            if unsafe {
                (dev_fns.create_command_pool)(
                    device,
                    addr_of!(pool_ci),
                    null(),
                    addr_of_mut!(command_pool),
                )
            } != VK_SUCCESS
                || command_pool == 0
            {
                // SAFETY: Cleans up timeline semaphore, device, instance, and loader on failure.
                unsafe {
                    (dev_fns.destroy_semaphore)(device, timeline_semaphore, null());
                    (dev_fns.destroy_device)(device, null());
                    (inst_fns.destroy_instance)(instance, null());
                }
                close_vulkan_library(module);
                return None;
            }

            let cb_ai = VkCommandBufferAllocateInfo {
                s_type: STYPE_COMMAND_BUFFER_ALLOCATE_INFO,
                p_next: null(),
                command_pool,
                level: VK_COMMAND_BUFFER_LEVEL_PRIMARY,
                command_buffer_count: 1,
            };
            let mut command_buffer: VkCommandBuffer = 0;
            // SAFETY: Allocates primary command buffer and cleans up on failure.
            if unsafe {
                (dev_fns.allocate_command_buffers)(
                    device,
                    addr_of!(cb_ai),
                    addr_of_mut!(command_buffer),
                )
            } != VK_SUCCESS
                || command_buffer == 0
            {
                // SAFETY: Cleans up command pool, timeline semaphore, device, instance, and loader.
                unsafe {
                    (dev_fns.destroy_command_pool)(device, command_pool, null());
                    (dev_fns.destroy_semaphore)(device, timeline_semaphore, null());
                    (dev_fns.destroy_device)(device, null());
                    (inst_fns.destroy_instance)(instance, null());
                }
                close_vulkan_library(module);
                return None;
            }

            let fence_ci = VkFenceCreateInfo {
                s_type: STYPE_FENCE_CREATE_INFO,
                p_next: null(),
                flags: 0,
            };
            let mut oneshot_fence: VkFence = 0;
            // SAFETY: Creates reusable fence for `submit_oneshot` (avoiding `vkQueueWaitIdle`).
            if unsafe {
                (dev_fns.create_fence)(
                    device,
                    addr_of!(fence_ci),
                    null(),
                    addr_of_mut!(oneshot_fence),
                )
            } != VK_SUCCESS
            {
                oneshot_fence = 0;
            }

            let (tx_q, tx_fam, tx_ded) = match (transfer_queue, transfer_queue_family) {
                (Some(q), Some(fam)) => (q, fam, true),
                _ => (queue, queue_family_index, false),
            };
            let (ac_q, ac_fam, ac_ded) = match (async_compute_queue, async_compute_queue_family) {
                (Some(q), Some(fam)) => (q, fam, true),
                _ => (queue, queue_family_index, false),
            };
            // SAFETY: Creates dedicated per-slot command pools and timeline semaphores for async transfer/compute.
            let Some(transfer_state) =
                (unsafe { create_async_queue_state(device, &dev_fns, tx_q, tx_fam, tx_ded) })
            else {
                // SAFETY: Cleans up previously created Vulkan objects on failure.
                unsafe {
                    if oneshot_fence != 0 {
                        (dev_fns.destroy_fence)(device, oneshot_fence, null());
                    }
                    (dev_fns.destroy_command_pool)(device, command_pool, null());
                    (dev_fns.destroy_semaphore)(device, timeline_semaphore, null());
                    (dev_fns.destroy_device)(device, null());
                    (inst_fns.destroy_instance)(instance, null());
                }
                close_vulkan_library(module);
                return None;
            };
            // SAFETY: Creates dedicated per-slot command pools and timeline semaphores for async compute.
            let Some(async_compute_state) =
                (unsafe { create_async_queue_state(device, &dev_fns, ac_q, ac_fam, ac_ded) })
            else {
                let mut tx_cleanup = transfer_state;
                // SAFETY: Cleans up transfer queue state and core Vulkan objects on failure.
                unsafe {
                    destroy_async_queue_state(device, &dev_fns, &mut tx_cleanup);
                    if oneshot_fence != 0 {
                        (dev_fns.destroy_fence)(device, oneshot_fence, null());
                    }
                    (dev_fns.destroy_command_pool)(device, command_pool, null());
                    (dev_fns.destroy_semaphore)(device, timeline_semaphore, null());
                    (dev_fns.destroy_device)(device, null());
                    (inst_fns.destroy_instance)(instance, null());
                }
                close_vulkan_library(module);
                return None;
            };
            let transfer_timeline_sem = transfer_state.timeline_semaphore;
            let async_compute_timeline_sem = async_compute_state.timeline_semaphore;

            let mut timestamp_pool: VkQueryPool = 0;
            if capabilities.timestamp_queries {
                let qp_ci = VkQueryPoolCreateInfo {
                    s_type: STYPE_QUERY_POOL_CREATE_INFO,
                    p_next: null(),
                    flags: 0,
                    query_type: VK_QUERY_TYPE_TIMESTAMP,
                    query_count: 2,
                    pipeline_statistics: 0,
                };
                // SAFETY: Creates 2-slot hardware timestamp query pool (`PROF-002`).
                if unsafe {
                    (dev_fns.create_query_pool)(
                        device,
                        addr_of!(qp_ci),
                        null(),
                        addr_of_mut!(timestamp_pool),
                    )
                } != VK_SUCCESS
                {
                    timestamp_pool = 0;
                }
            }

            Some(Self {
                module,
                instance,
                physical_device: chosen_gpu,
                device,
                queue,
                queue_family_index,
                async_compute_queue,
                async_compute_queue_family,
                transfer_queue,
                transfer_queue_family,
                mem_props,
                slab_pool: std::sync::Mutex::new(VkSlabPool::default()),
                command_pool,
                command_buffer,
                oneshot_fence,
                timeline_semaphore,
                last_signaled_timeline: 0,
                transfer_timeline_sem,
                async_compute_timeline_sem,
                transfer_state: std::sync::Mutex::new(transfer_state),
                async_compute_state: std::sync::Mutex::new(async_compute_state),
                staging_ring: std::sync::Mutex::new(None),
                timestamp_pool,
                swapchain: None,
                inst_fns,
                dev_fns,
                hw_rt_enabled: has_hw_rt,
                sampler_anisotropy,
                texture_compression_bc,
                nonuniform_sampled_indexing,
                adapter_name,
                vendor_id: chosen_props.vendor_id,
                device_id: chosen_props.device_id,
                driver_version: chosen_props.driver_version,
                timestamp_period_ns: if chosen_props.limits_prefix.timestamp_period.is_finite()
                    && chosen_props.limits_prefix.timestamp_period > 0.0
                {
                    chosen_props.limits_prefix.timestamp_period
                } else {
                    1.0
                },
                last_gpu_timestamp_ticks: 0,
                capabilities,
                validation_enabled,
            })
        }

        #[allow(clippy::too_many_lines)]
        unsafe fn load_device_fns(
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

        pub(crate) fn find_host_visible_mem_type(&self, type_bits: u32) -> Option<u32> {
            let required =
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
            (0..self.mem_props.memory_type_count).find(|&idx| {
                (type_bits & (1 << idx)) != 0
                    && (self.mem_props.memory_types[idx as usize].property_flags & required)
                        == required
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
                    (self.dev_fns.map_memory)(
                        self.device,
                        mem,
                        0,
                        slab_size,
                        0,
                        addr_of_mut!(mapped),
                    )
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
                (self.dev_fns.create_buffer)(
                    self.device,
                    addr_of!(buf_ci),
                    null(),
                    addr_of_mut!(buf),
                )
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
            if unsafe { (self.dev_fns.bind_buffer_memory)(self.device, buf, mem, 0) } != VK_SUCCESS
            {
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
                (self.dev_fns.create_buffer)(
                    self.device,
                    addr_of!(buf_ci),
                    null(),
                    addr_of_mut!(buf),
                )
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
                                (self.dev_fns.cmd_copy_buffer)(
                                    cmd,
                                    src_buf,
                                    buf,
                                    1,
                                    addr_of!(region),
                                );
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
                let sub_res = (self.dev_fns.queue_submit)(
                    self.queue,
                    1,
                    addr_of!(submit),
                    self.oneshot_fence,
                );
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
                    let _ =
                        (self.dev_fns.reset_fences)(self.device, 1, addr_of!(self.oneshot_fence));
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
            let sub_res =
                unsafe { (self.dev_fns.queue_submit)(state.queue, 1, addr_of!(submit), 0) };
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
            let res = unsafe {
                (self.dev_fns.wait_semaphores)(self.device, addr_of!(wait), 15_000_000_000)
            };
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

        /// Allocates a persistently mapped `HOST_VISIBLE | HOST_COHERENT` ring upload buffer (optionally
        /// BDA-addressable for `TLAS` instance uploads) mapped once at creation so per-frame uploads
        /// perform a single `memcpy` with zero `vkMapMemory`/`vkAllocateMemory` calls (`GPU-005`).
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
                (self.dev_fns.create_buffer)(
                    self.device,
                    addr_of!(buf_ci),
                    null(),
                    addr_of_mut!(buf),
                )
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

        fn destroy_swapchain_state(&mut self) {
            if let Some(sc) = self.swapchain.take() {
                // SAFETY: Waits for GPU idle before tearing down swapchain synchronization & surface.
                unsafe {
                    let _ = (self.dev_fns.device_wait_idle)(self.device);
                    for sem in sc.render_done_semaphores {
                        (self.dev_fns.destroy_semaphore)(self.device, sem, null());
                    }
                    if sc.acquire_fence != 0 {
                        (self.dev_fns.destroy_fence)(self.device, sc.acquire_fence, null());
                    }
                    if sc.present_stage_mapped != 0 {
                        (self.dev_fns.unmap_memory)(self.device, sc.present_stage_mem);
                    }
                    if sc.present_stage_buf != 0 {
                        (self.dev_fns.destroy_buffer)(self.device, sc.present_stage_buf, null());
                    }
                    if sc.present_stage_mem != 0 {
                        (self.dev_fns.free_memory)(self.device, sc.present_stage_mem, null());
                    }
                    if let Some(destroy_sc) = self.dev_fns.destroy_swapchain_khr {
                        destroy_sc(self.device, sc.swapchain, null());
                    }
                    if let Some(destroy_surf) = self.inst_fns.destroy_surface_khr {
                        destroy_surf(self.instance, sc.surface, null());
                    }
                }
            }
        }

        #[allow(clippy::too_many_lines)]
        pub(crate) fn attach_surface(&mut self, desc: &SurfaceDesc) -> Result<(), RhiError> {
            self.destroy_swapchain_state();
            if desc.hwnd <= 1 || (cfg!(target_os = "linux") && desc.hinstance == 0) {
                return Err(RhiError::BackendInitFailed);
            }
            let (
                Some(get_support),
                Some(get_caps),
                Some(get_formats),
                Some(create_sc),
                Some(get_images),
            ) = (
                self.inst_fns.get_surface_support_khr,
                self.inst_fns.get_surface_capabilities_khr,
                self.inst_fns.get_surface_formats_khr,
                self.dev_fns.create_swapchain_khr,
                self.dev_fns.get_swapchain_images_khr,
            )
            else {
                return Err(RhiError::BackendInitFailed);
            };

            let mut surface: VkSurfaceKHR = 0;
            #[cfg(target_os = "windows")]
            {
                let Some(create_surf) = self.inst_fns.create_win32_surface_khr else {
                    return Err(RhiError::BackendInitFailed);
                };
                let surf_ci = VkWin32SurfaceCreateInfoKHR {
                    s_type: STYPE_WIN32_SURFACE_CREATE_INFO_KHR,
                    p_next: null(),
                    flags: 0,
                    hinstance: desc.hinstance,
                    hwnd: desc.hwnd,
                };
                // SAFETY: `desc.hwnd` and `desc.hinstance` identify a live Win32 window.
                if unsafe {
                    create_surf(
                        self.instance,
                        addr_of!(surf_ci),
                        null(),
                        addr_of_mut!(surface),
                    )
                } != VK_SUCCESS
                    || surface == 0
                {
                    return Err(RhiError::BackendInitFailed);
                }
            }
            #[cfg(target_os = "linux")]
            {
                let Some(create_surf) = self.inst_fns.create_xlib_surface_khr else {
                    return Err(RhiError::BackendInitFailed);
                };
                let surf_ci = VkXlibSurfaceCreateInfoKHR {
                    s_type: STYPE_XLIB_SURFACE_CREATE_INFO_KHR,
                    p_next: null(),
                    flags: 0,
                    dpy: desc.hinstance,
                    window: desc.hwnd,
                };
                // SAFETY: `desc.hinstance` (`Display*`) and `desc.hwnd` (`Window`) identify a live X11 window.
                if unsafe {
                    create_surf(
                        self.instance,
                        addr_of!(surf_ci),
                        null(),
                        addr_of_mut!(surface),
                    )
                } != VK_SUCCESS
                    || surface == 0
                {
                    return Err(RhiError::BackendInitFailed);
                }
            }

            let mut supported = 0u32;
            // SAFETY: Satisfies VUID-VkSwapchainCreateInfoKHR-surface-01270 by querying queue support.
            let _ = unsafe {
                get_support(
                    self.physical_device,
                    self.queue_family_index,
                    surface,
                    addr_of_mut!(supported),
                )
            };
            if supported == 0 {
                if let Some(destroy_surf) = self.inst_fns.destroy_surface_khr {
                    // SAFETY: Destroys unsupported `surface`.
                    unsafe {
                        destroy_surf(self.instance, surface, null());
                    }
                }
                return Err(RhiError::BackendInitFailed);
            }

            let mut caps = VkSurfaceCapabilitiesKHR::default();
            // SAFETY: Queries surface capabilities.
            if unsafe { get_caps(self.physical_device, surface, addr_of_mut!(caps)) } != VK_SUCCESS
            {
                if let Some(destroy_surf) = self.inst_fns.destroy_surface_khr {
                    // SAFETY: Cleans up `surface` on capability query error.
                    unsafe {
                        destroy_surf(self.instance, surface, null());
                    }
                }
                return Err(RhiError::BackendInitFailed);
            }

            let mut fmt_count = 0u32;
            // SAFETY: Queries supported surface format count.
            let _ = unsafe {
                get_formats(
                    self.physical_device,
                    surface,
                    addr_of_mut!(fmt_count),
                    null_mut(),
                )
            };
            let mut formats = vec![VkSurfaceFormatKHR::default(); fmt_count.max(1) as usize];
            if fmt_count > 0 {
                // SAFETY: Populates `formats`.
                let _ = unsafe {
                    get_formats(
                        self.physical_device,
                        surface,
                        addr_of_mut!(fmt_count),
                        formats.as_mut_ptr(),
                    )
                };
            }
            let chosen_fmt = formats[..fmt_count.max(1) as usize]
                .iter()
                .copied()
                .find(|f| f.format == 44 || f.format == VK_FORMAT_R8G8B8A8_UNORM)
                .unwrap_or(formats[0]);

            let extent = if caps.current_extent.width == u32::MAX {
                VkExtent2D {
                    width: desc
                        .width
                        .clamp(caps.min_image_extent.width, caps.max_image_extent.width),
                    height: desc
                        .height
                        .clamp(caps.min_image_extent.height, caps.max_image_extent.height),
                }
            } else {
                caps.current_extent
            };
            // Guard minimized `0×0` swapchain extent (`VUID-VkSwapchainCreateInfoKHR-imageExtent-01689`).
            if extent.width == 0 || extent.height == 0 {
                if let Some(destroy_surf) = self.inst_fns.destroy_surface_khr {
                    // SAFETY: Releases `surface` cleanly while window is minimized (`0×0`).
                    unsafe {
                        destroy_surf(self.instance, surface, null());
                    }
                }
                return Err(RhiError::InvalidDescriptorSlot);
            }
            let mut has_mailbox = false;
            let mut has_immediate = false;
            if let Some(get_modes) = self.inst_fns.get_surface_present_modes_khr {
                let mut mode_count = 0u32;
                // SAFETY: Queries supported swapchain presentation modes for `surface`.
                let _ = unsafe {
                    get_modes(
                        self.physical_device,
                        surface,
                        addr_of_mut!(mode_count),
                        null_mut(),
                    )
                };
                if mode_count > 0 {
                    let mut modes = vec![VK_PRESENT_MODE_FIFO_KHR; mode_count as usize];
                    // SAFETY: `modes` holds `mode_count` elements.
                    let _ = unsafe {
                        get_modes(
                            self.physical_device,
                            surface,
                            addr_of_mut!(mode_count),
                            modes.as_mut_ptr(),
                        )
                    };
                    let valid = &modes[..mode_count as usize];
                    has_mailbox = valid.contains(&VK_PRESENT_MODE_MAILBOX_KHR);
                    has_immediate = valid.contains(&VK_PRESENT_MODE_IMMEDIATE_KHR);
                }
            }

            let chosen_present_mode = if desc.vsync {
                VK_PRESENT_MODE_FIFO_KHR
            } else if has_mailbox {
                VK_PRESENT_MODE_MAILBOX_KHR
            } else if has_immediate {
                VK_PRESENT_MODE_IMMEDIATE_KHR
            } else {
                VK_PRESENT_MODE_FIFO_KHR
            };
            let wanted_images = if chosen_present_mode == VK_PRESENT_MODE_MAILBOX_KHR {
                3
            } else {
                2
            };
            let mut min_images = caps.min_image_count.max(wanted_images);
            if caps.max_image_count > 0 && min_images > caps.max_image_count {
                min_images = caps.max_image_count;
            }

            let sc_ci = VkSwapchainCreateInfoKHR {
                s_type: STYPE_SWAPCHAIN_CREATE_INFO_KHR,
                p_next: null(),
                flags: 0,
                surface,
                min_image_count: min_images,
                image_format: chosen_fmt.format,
                image_color_space: chosen_fmt.color_space,
                image_extent: extent,
                image_array_layers: 1,
                image_usage: VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                image_sharing_mode: 0,
                queue_family_index_count: 0,
                p_queue_family_indices: null(),
                pre_transform: caps.current_transform,
                composite_alpha: VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR,
                present_mode: chosen_present_mode,
                clipped: 1,
                old_swapchain: 0,
            };

            let mut swapchain: VkSwapchainKHR = 0;
            // SAFETY: Creates `VkSwapchainKHR` for `surface`.
            if unsafe {
                create_sc(
                    self.device,
                    addr_of!(sc_ci),
                    null(),
                    addr_of_mut!(swapchain),
                )
            } != VK_SUCCESS
                || swapchain == 0
            {
                if let Some(destroy_surf) = self.inst_fns.destroy_surface_khr {
                    // SAFETY: Cleans up `surface`.
                    unsafe {
                        destroy_surf(self.instance, surface, null());
                    }
                }
                return Err(RhiError::BackendInitFailed);
            }

            let mut img_count = 0u32;
            // SAFETY: Queries swapchain image count.
            let img_cnt_res =
                unsafe { get_images(self.device, swapchain, addr_of_mut!(img_count), null_mut()) };
            if img_cnt_res != VK_SUCCESS || img_count == 0 {
                if let Some(destroy_sc) = self.dev_fns.destroy_swapchain_khr {
                    // SAFETY: Destroys swapchain on image query error.
                    unsafe {
                        destroy_sc(self.device, swapchain, null());
                    }
                }
                if let Some(destroy_surf) = self.inst_fns.destroy_surface_khr {
                    // SAFETY: Destroys surface on image query error.
                    unsafe {
                        destroy_surf(self.instance, surface, null());
                    }
                }
                return Err(RhiError::BackendInitFailed);
            }
            let mut images = vec![0u64; img_count as usize];
            // SAFETY: Retrieves swapchain image handles.
            if unsafe {
                get_images(
                    self.device,
                    swapchain,
                    addr_of_mut!(img_count),
                    images.as_mut_ptr(),
                )
            } != VK_SUCCESS
            {
                if let Some(destroy_sc) = self.dev_fns.destroy_swapchain_khr {
                    // SAFETY: Destroys swapchain on error.
                    unsafe {
                        destroy_sc(self.device, swapchain, null());
                    }
                }
                if let Some(destroy_surf) = self.inst_fns.destroy_surface_khr {
                    // SAFETY: Destroys surface on error.
                    unsafe {
                        destroy_surf(self.instance, surface, null());
                    }
                }
                return Err(RhiError::BackendInitFailed);
            }

            let fence_ci = VkFenceCreateInfo {
                s_type: STYPE_FENCE_CREATE_INFO,
                p_next: null(),
                flags: 0,
            };
            let mut acquire_fence: VkFence = 0;
            // SAFETY: Creates fence used for `vkAcquireNextImageKHR`.
            if unsafe {
                (self.dev_fns.create_fence)(
                    self.device,
                    addr_of!(fence_ci),
                    null(),
                    addr_of_mut!(acquire_fence),
                )
            } != VK_SUCCESS
            {
                if let Some(destroy_sc) = self.dev_fns.destroy_swapchain_khr {
                    // SAFETY: Destroys swapchain on fence creation failure.
                    unsafe {
                        destroy_sc(self.device, swapchain, null());
                    }
                }
                if let Some(destroy_surf) = self.inst_fns.destroy_surface_khr {
                    // SAFETY: Destroys surface on fence creation failure.
                    unsafe {
                        destroy_surf(self.instance, surface, null());
                    }
                }
                return Err(RhiError::BackendInitFailed);
            }

            let bin_sem_ci = VkSemaphoreCreateInfo {
                s_type: STYPE_SEMAPHORE_CREATE_INFO,
                p_next: null(),
                flags: 0,
            };
            // Allocate `images.len().max(3) + 2` present semaphores so submission-paced cycling
            // never reuses a semaphore still referenced by an in-flight present engine operation.
            let sem_count = images.len().max(3) + 2;
            let mut render_done_semaphores = Vec::with_capacity(sem_count);
            for _ in 0..sem_count {
                let mut s: VkSemaphore = 0;
                // SAFETY: Creates binary semaphore for `vkQueuePresentKHR`.
                if unsafe {
                    (self.dev_fns.create_semaphore)(
                        self.device,
                        addr_of!(bin_sem_ci),
                        null(),
                        addr_of_mut!(s),
                    )
                } != VK_SUCCESS
                    || s == 0
                {
                    // SAFETY: Cleans up partially created semaphores, fence, swapchain, and surface.
                    unsafe {
                        for prev_s in render_done_semaphores {
                            (self.dev_fns.destroy_semaphore)(self.device, prev_s, null());
                        }
                        (self.dev_fns.destroy_fence)(self.device, acquire_fence, null());
                        if let Some(destroy_sc) = self.dev_fns.destroy_swapchain_khr {
                            destroy_sc(self.device, swapchain, null());
                        }
                        if let Some(destroy_surf) = self.inst_fns.destroy_surface_khr {
                            destroy_surf(self.instance, surface, null());
                        }
                    }
                    return Err(RhiError::BackendInitFailed);
                }
                render_done_semaphores.push(s);
            }

            let stage_cap = (u64::from(extent.width) * u64::from(extent.height) * 4).max(64);
            let Ok((present_stage_buf, present_stage_mem, present_stage_mapped, _)) = self
                .create_persistent_mapped_buffer(
                    stage_cap,
                    crate::vk_rt::VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                    None,
                )
            else {
                // SAFETY: Cleans up swapchain resources when staging allocation fails.
                unsafe {
                    for s in render_done_semaphores {
                        (self.dev_fns.destroy_semaphore)(self.device, s, null());
                    }
                    (self.dev_fns.destroy_fence)(self.device, acquire_fence, null());
                    if let Some(destroy_sc) = self.dev_fns.destroy_swapchain_khr {
                        destroy_sc(self.device, swapchain, null());
                    }
                    if let Some(destroy_surf) = self.inst_fns.destroy_surface_khr {
                        destroy_surf(self.instance, surface, null());
                    }
                }
                return Err(RhiError::OutOfDeviceMemory);
            };

            self.swapchain = Some(SwapchainState {
                surface,
                swapchain,
                images,
                image_format: chosen_fmt.format,
                extent,
                acquire_fence,
                render_done_semaphores,
                present_sem_cursor: std::sync::atomic::AtomicUsize::new(0),
                needs_recreate: std::sync::atomic::AtomicBool::new(false),
                present_stage_buf,
                present_stage_mem,
                present_stage_mapped,
                present_stage_cap: stage_cap as usize,
            });
            Ok(())
        }

        #[allow(clippy::too_many_lines)]
        pub(crate) fn submit_frame(&mut self, requested_timeline: u64) -> Result<u64, RhiError> {
            let next_timeline_value = requested_timeline.max(self.last_signaled_timeline + 1);
            self.last_signaled_timeline = next_timeline_value;
            // SAFETY: Resets command pool and begins primary one-time command buffer.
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
            }

            let mut acquired_image_idx: Option<u32> = None;
            let mut present_sem: VkSemaphore = 0;

            if let (Some(sc), Some(acquire_fn)) =
                (self.swapchain.as_ref(), self.dev_fns.acquire_next_image_khr)
            {
                let mut img_idx = 0u32;
                // SAFETY: Acquires next swapchain image signaling `sc.acquire_fence`.
                let acq_res = unsafe {
                    acquire_fn(
                        self.device,
                        sc.swapchain,
                        1_000_000_000,
                        0,
                        sc.acquire_fence,
                        addr_of_mut!(img_idx),
                    )
                };
                if acq_res == VK_SUCCESS || acq_res == VK_SUBOPTIMAL_KHR {
                    if acq_res == VK_SUBOPTIMAL_KHR {
                        sc.mark_out_of_date();
                    }
                    // SAFETY: Waits for and resets `sc.acquire_fence`.
                    unsafe {
                        let _ = (self.dev_fns.wait_for_fences)(
                            self.device,
                            1,
                            addr_of!(sc.acquire_fence),
                            1,
                            1_000_000_000,
                        );
                        let _ =
                            (self.dev_fns.reset_fences)(self.device, 1, addr_of!(sc.acquire_fence));
                    }
                    let img = sc.images[img_idx as usize];
                    present_sem = sc.next_present_semaphore();
                    acquired_image_idx = Some(img_idx);

                    let range = VkImageSubresourceRange {
                        aspect_mask: VK_IMAGE_ASPECT_COLOR_BIT,
                        base_mip_level: 0,
                        level_count: 1,
                        base_array_layer: 0,
                        layer_count: 1,
                    };
                    let to_clear = VkImageMemoryBarrier {
                        s_type: STYPE_IMAGE_MEMORY_BARRIER,
                        p_next: null(),
                        src_access_mask: 0,
                        dst_access_mask: VK_ACCESS_TRANSFER_WRITE_BIT,
                        old_layout: VK_IMAGE_LAYOUT_UNDEFINED,
                        new_layout: VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                        src_queue_family_index: u32::MAX,
                        dst_queue_family_index: u32::MAX,
                        image: img,
                        subresource_range: range,
                    };
                    let pulse = ((next_timeline_value % 120) as f32 / 120.0
                        * std::f32::consts::TAU)
                        .sin()
                        .mul_add(0.03, 0.08);
                    let clear = VkClearColorValue {
                        float32: [0.05, pulse, 0.14, 1.0],
                    };
                    let to_present = VkImageMemoryBarrier {
                        s_type: STYPE_IMAGE_MEMORY_BARRIER,
                        p_next: null(),
                        src_access_mask: VK_ACCESS_TRANSFER_WRITE_BIT,
                        dst_access_mask: 0,
                        old_layout: VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                        new_layout: VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
                        src_queue_family_index: u32::MAX,
                        dst_queue_family_index: u32::MAX,
                        image: img,
                        subresource_range: range,
                    };
                    // SAFETY: Records layout transition, clear color, and present transition.
                    unsafe {
                        (self.dev_fns.cmd_pipeline_barrier)(
                            self.command_buffer,
                            VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                            VK_PIPELINE_STAGE_TRANSFER_BIT,
                            0,
                            0,
                            null(),
                            0,
                            null(),
                            1,
                            addr_of!(to_clear),
                        );
                        (self.dev_fns.cmd_clear_color_image)(
                            self.command_buffer,
                            img,
                            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                            addr_of!(clear),
                            1,
                            addr_of!(range),
                        );
                        (self.dev_fns.cmd_pipeline_barrier)(
                            self.command_buffer,
                            VK_PIPELINE_STAGE_TRANSFER_BIT,
                            VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                            0,
                            0,
                            null(),
                            0,
                            null(),
                            1,
                            addr_of!(to_present),
                        );
                    }
                } else if acq_res == VK_ERROR_DEVICE_LOST {
                    return Err(RhiError::DeviceLost);
                } else if acq_res == VK_ERROR_OUT_OF_DATE_KHR {
                    sc.mark_out_of_date();
                }
            }

            // SAFETY: Ends command buffer recording.
            unsafe {
                let _ = (self.dev_fns.end_command_buffer)(self.command_buffer);
            }

            let signal_sems = [self.timeline_semaphore, present_sem];
            let signal_vals = [next_timeline_value, 0u64];
            let sig_count = if acquired_image_idx.is_some() {
                2u32
            } else {
                1u32
            };

            let timeline_submit = VkTimelineSemaphoreSubmitInfo {
                s_type: STYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO,
                p_next: null(),
                wait_semaphore_value_count: 0,
                p_wait_semaphore_values: null(),
                signal_semaphore_value_count: sig_count,
                p_signal_semaphore_values: signal_vals.as_ptr(),
            };
            let submit_info = VkSubmitInfo {
                s_type: STYPE_SUBMIT_INFO,
                p_next: addr_of!(timeline_submit).cast::<c_void>(),
                wait_semaphore_count: 0,
                p_wait_semaphores: null(),
                p_wait_dst_stage_mask: null(),
                command_buffer_count: 1,
                p_command_buffers: addr_of!(self.command_buffer),
                signal_semaphore_count: sig_count,
                p_signal_semaphores: signal_sems.as_ptr(),
            };

            // SAFETY: Submits command buffer signaling hardware timeline semaphore.
            let sub_res =
                unsafe { (self.dev_fns.queue_submit)(self.queue, 1, addr_of!(submit_info), 0) };
            if sub_res == VK_ERROR_DEVICE_LOST {
                return Err(RhiError::DeviceLost);
            }
            if sub_res != VK_SUCCESS {
                return Err(RhiError::BackendInitFailed);
            }

            if let (Some(img_idx), Some(sc), Some(present_fn)) = (
                acquired_image_idx,
                self.swapchain.as_ref(),
                self.dev_fns.queue_present_khr,
            ) {
                let present_info = VkPresentInfoKHR {
                    s_type: STYPE_PRESENT_INFO_KHR,
                    p_next: null(),
                    wait_semaphore_count: 1,
                    p_wait_semaphores: addr_of!(present_sem),
                    swapchain_count: 1,
                    p_swapchains: addr_of!(sc.swapchain),
                    p_image_indices: addr_of!(img_idx),
                    p_results: null_mut(),
                };
                // SAFETY: Presents swapchain image waiting on binary `present_sem`, then synchronizes queue.
                unsafe {
                    let pres_res = present_fn(self.queue, addr_of!(present_info));
                    if pres_res == VK_ERROR_DEVICE_LOST {
                        return Err(RhiError::DeviceLost);
                    }
                    if pres_res == VK_ERROR_OUT_OF_DATE_KHR || pres_res == VK_SUBOPTIMAL_KHR {
                        sc.mark_out_of_date();
                    }
                    let _ = (self.dev_fns.queue_wait_idle)(self.queue);
                }
            }

            let wait_info = VkSemaphoreWaitInfo {
                s_type: STYPE_SEMAPHORE_WAIT_INFO,
                p_next: null(),
                flags: 0,
                semaphore_count: 1,
                p_semaphores: addr_of!(self.timeline_semaphore),
                p_values: addr_of!(next_timeline_value),
            };
            // SAFETY: Confirms timeline semaphore reached `next_timeline_value` on hardware.
            let wait_res = unsafe {
                (self.dev_fns.wait_semaphores)(self.device, addr_of!(wait_info), 1_000_000_000)
            };
            if wait_res == VK_ERROR_DEVICE_LOST {
                return Err(RhiError::DeviceLost);
            }
            Ok(next_timeline_value)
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
                    let _ = (self.dev_fns.begin_command_buffer)(
                        self.command_buffer,
                        addr_of!(begin_info),
                    );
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
                    (self.dev_fns.cmd_dispatch)(
                        self.command_buffer,
                        cluster_count.div_ceil(64),
                        1,
                        1,
                    );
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
                    let _ = (self.dev_fns.wait_semaphores)(
                        self.device,
                        addr_of!(wait_info),
                        2_000_000_000,
                    );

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
}

#[cfg(not(any(target_os = "windows", target_os = "linux")))]
mod imp {
    use super::{DeviceCapabilities, RhiError, SurfaceDesc};

    #[allow(clippy::struct_excessive_bools)]
    pub(crate) struct VulkanHardwareRuntime {
        pub(crate) adapter_name: String,
        pub(crate) vendor_id: u32,
        pub(crate) device_id: u32,
        pub(crate) driver_version: u32,
        pub(crate) timestamp_period_ns: f32,
        pub(crate) last_gpu_timestamp_ticks: u64,
        pub(crate) capabilities: DeviceCapabilities,
        pub(crate) validation_enabled: bool,
    }

    impl VulkanHardwareRuntime {
        pub(crate) fn try_connect(_enable_validation: bool) -> Option<Self> {
            None
        }

        pub(crate) fn attach_surface(&mut self, _desc: &SurfaceDesc) -> Result<(), RhiError> {
            Err(RhiError::BackendInitFailed)
        }

        pub(crate) fn submit_frame(&mut self, next_timeline_value: u64) -> Result<u64, RhiError> {
            Ok(next_timeline_value)
        }

        pub(crate) fn execute_spirv_cull_pass(
            &mut self,
            _spirv_bytes: &[u8],
            _entry_point: &str,
            _camera_bytes: &[u8],
            _meshlet_bounds_bytes: &[u8],
            _cluster_count: u32,
            _next_timeline_value: u64,
        ) -> Result<Vec<u32>, RhiError> {
            Err(RhiError::BackendInitFailed)
        }

        pub(crate) fn execute_hardware_ray_query_pass(
            &mut self,
            _spirv_bytes: &[u8],
            _entry_point: &str,
            _vertices_xyz: &[[f32; 3]],
            _indices: &[u32],
            _probe_bytes: &[u8],
            _probe_count: u32,
            _next_timeline_value: u64,
        ) -> Result<Vec<u32>, RhiError> {
            Err(RhiError::BackendInitFailed)
        }

        pub(crate) fn present_rgba8_frame(
            &mut self,
            _src_w: u32,
            _src_h: u32,
            _rgba8: &[u8],
            next_timeline_value: u64,
        ) -> Result<u64, RhiError> {
            Ok(next_timeline_value)
        }

        pub(crate) fn present_rgba8_letterboxed(
            &mut self,
            _src_w: u32,
            _src_h: u32,
            _rgba8: &[u8],
            _dst_rect: Option<[u32; 4]>,
            next_timeline_value: u64,
        ) -> Result<u64, RhiError> {
            Ok(next_timeline_value)
        }
    }
}

pub(crate) use imp::VulkanHardwareRuntime;
