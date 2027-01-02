use std::ffi::{c_char, c_void};

pub(super) type Hmodule = isize;
pub(super) type VkInstance = usize;
pub(super) type VkPhysicalDevice = usize;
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

pub(super) const VK_API_VERSION_1_3: u32 = (1 << 22) | (3 << 12);
pub(super) const VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU: u32 = 2;
pub(super) const VK_QUEUE_GRAPHICS_BIT: u32 = 0x0000_0001;
pub(super) const VK_QUEUE_COMPUTE_BIT: u32 = 0x0000_0002;
pub(super) const VK_QUEUE_TRANSFER_BIT: u32 = 0x0000_0004;

pub(crate) const VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT: u32 = 0x0000_0002;
pub(crate) const VK_COMMAND_BUFFER_LEVEL_PRIMARY: u32 = 0;
pub(crate) const VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT: u32 = 0x0000_0001;

pub(super) const VK_SEMAPHORE_TYPE_TIMELINE: u32 = 1;
pub(super) const VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT: u32 = 0x0000_0010;
pub(crate) const VK_BUFFER_USAGE_TRANSFER_DST_BIT: u32 = 0x0000_0002;
pub(crate) const VK_BUFFER_USAGE_STORAGE_BUFFER_BIT: u32 = 0x0000_0020;
pub(crate) const VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT: u32 = 0x0000_0100;
pub(super) const VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT: u32 = 0x0000_0001;
pub(super) const VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT: u32 = 0x0000_0002;
pub(super) const VK_MEMORY_PROPERTY_HOST_COHERENT_BIT: u32 = 0x0000_0004;

pub(crate) const VK_SHADER_STAGE_COMPUTE_BIT: u32 = 0x0000_0020;
pub(crate) const VK_PIPELINE_BIND_POINT_COMPUTE: u32 = 1;
pub(crate) const VK_DESCRIPTOR_TYPE_SAMPLER: u32 = 0;
pub(crate) const VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE: u32 = 2;
pub(super) const VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER: u32 = 6;
pub(crate) const VK_DESCRIPTOR_TYPE_STORAGE_BUFFER: u32 = 7;

pub(super) const VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT: u32 = 0x0000_0010;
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

pub(super) const VK_PRESENT_MODE_IMMEDIATE_KHR: u32 = 0;
pub(super) const VK_PRESENT_MODE_MAILBOX_KHR: u32 = 1;
pub(super) const VK_PRESENT_MODE_FIFO_KHR: u32 = 2;
pub(super) const VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR: u32 = 0x0000_0001;

pub(super) const STYPE_APPLICATION_INFO: u32 = 0;
pub(super) const STYPE_INSTANCE_CREATE_INFO: u32 = 1;
pub(super) const STYPE_DEVICE_QUEUE_CREATE_INFO: u32 = 2;
pub(super) const STYPE_DEVICE_CREATE_INFO: u32 = 3;
pub(crate) const STYPE_SUBMIT_INFO: u32 = 4;
pub(crate) const STYPE_MEMORY_ALLOCATE_INFO: u32 = 5;
pub(super) const STYPE_FENCE_CREATE_INFO: u32 = 8;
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
pub(super) const STYPE_SWAPCHAIN_CREATE_INFO_KHR: u32 = 1_000_001_000;
pub(crate) const STYPE_PRESENT_INFO_KHR: u32 = 1_000_001_001;
#[cfg(target_os = "linux")]
pub(super) const STYPE_XLIB_SURFACE_CREATE_INFO_KHR: u32 = 1_000_004_000;
#[cfg(target_os = "windows")]
pub(super) const STYPE_WIN32_SURFACE_CREATE_INFO_KHR: u32 = 1_000_009_000;
pub(super) const STYPE_PHYSICAL_DEVICE_FEATURES_2: u32 = 1_000_059_000;
pub(super) const STYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR: u32 = 1_000_150_013;
pub(super) const STYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_FEATURES: u32 = 1_000_161_001;
pub(super) const STYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES: u32 = 1_000_207_000;
pub(super) const STYPE_SEMAPHORE_TYPE_CREATE_INFO: u32 = 1_000_207_002;
pub(crate) const STYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO: u32 = 1_000_207_003;
pub(crate) const STYPE_SEMAPHORE_WAIT_INFO: u32 = 1_000_207_004;
pub(super) const STYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES: u32 = 1_000_257_000;
pub(super) const STYPE_PHYSICAL_DEVICE_MESH_SHADER_FEATURES_EXT: u32 = 1_000_328_000;
pub(super) const STYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR: u32 = 1_000_348_013;

pub(super) type FnGetInstanceProcAddr =
    unsafe extern "system" fn(VkInstance, *const c_char) -> *mut c_void;
pub(super) type FnGetDeviceProcAddr =
    unsafe extern "system" fn(VkDevice, *const c_char) -> *mut c_void;

#[repr(C)]
pub(super) struct VkApplicationInfo {
    pub(super) s_type: u32,
    pub(super) p_next: *const c_void,
    pub(super) p_application_name: *const c_char,
    pub(super) application_version: u32,
    pub(super) p_engine_name: *const c_char,
    pub(super) engine_version: u32,
    pub(super) api_version: u32,
}

#[repr(C)]
pub(super) struct VkInstanceCreateInfo {
    pub(super) s_type: u32,
    pub(super) p_next: *const c_void,
    pub(super) flags: u32,
    pub(super) p_application_info: *const VkApplicationInfo,
    pub(super) enabled_layer_count: u32,
    pub(super) pp_enabled_layer_names: *const *const c_char,
    pub(super) enabled_extension_count: u32,
    pub(super) pp_enabled_extension_names: *const *const c_char,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct VkLayerProperties {
    pub(super) layer_name: [u8; 256],
    pub(super) spec_version: u32,
    pub(super) implementation_version: u32,
    pub(super) description: [u8; 256],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct VkExtensionProperties {
    pub(super) extension_name: [u8; 256],
    pub(super) spec_version: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct VkPhysicalDeviceLimitsPrefix {
    pub(super) u32_group_0: [u32; 11],
    pub(super) buffer_image_granularity: u64,
    pub(super) sparse_address_space_size: u64,
    pub(super) u32_group_1: [u32; 51],
    pub(super) f32_group_0: [f32; 2],
    pub(super) max_viewports: u32,
    pub(super) max_viewport_dimensions: [u32; 2],
    pub(super) viewport_bounds_range: [f32; 2],
    pub(super) viewport_sub_pixel_bits: u32,
    pub(super) min_memory_map_alignment: usize,
    pub(super) u64_alignments: [u64; 3],
    pub(super) texel_offsets: [i32; 4],
    pub(super) interp_offsets: [f32; 2],
    pub(super) u32_group_2: [u32; 15],
    pub(super) timestamp_compute_and_graphics: u32,
    pub(super) timestamp_period: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct VkPhysicalDeviceHeader {
    pub(super) api_version: u32,
    pub(super) driver_version: u32,
    pub(super) vendor_id: u32,
    pub(super) device_id: u32,
    pub(super) device_type: u32,
    pub(super) device_name: [u8; 256],
    pub(super) pipeline_cache_uuid: [u8; 16],
    pub(super) limits_prefix: VkPhysicalDeviceLimitsPrefix,
    // Remaining `VkPhysicalDeviceLimits` + `SparseProperties` pad generously.
    pub(super) padding_limits_and_sparse: [u8; 640],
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
pub(super) struct VkQueueFamilyProperties {
    pub(super) queue_flags: u32,
    pub(super) queue_count: u32,
    pub(super) timestamp_valid_bits: u32,
    pub(super) min_image_transfer_granularity: VkExtent3D,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct VkMemoryType {
    pub(super) property_flags: u32,
    pub(super) heap_index: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct VkMemoryHeap {
    pub(super) size: u64,
    pub(super) flags: u32,
    pub(super) pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
#[allow(clippy::struct_field_names)]
pub(super) struct VkPhysicalDeviceMemoryProperties {
    pub(super) memory_type_count: u32,
    pub(super) memory_types: [VkMemoryType; 32],
    pub(super) memory_heap_count: u32,
    pub(super) memory_heaps: [VkMemoryHeap; 16],
}

#[repr(C)]
pub(super) struct VkPhysicalDeviceTimelineSemaphoreFeatures {
    pub(super) s_type: u32,
    pub(super) p_next: *mut c_void,
    pub(super) timeline_semaphore: u32,
}

#[repr(C)]
pub(super) struct VkPhysicalDeviceDescriptorIndexingFeatures {
    pub(super) s_type: u32,
    pub(super) p_next: *mut c_void,
    pub(super) flags: [u32; 20],
}

#[repr(C)]
pub(super) struct VkPhysicalDeviceFeatures2 {
    pub(super) s_type: u32,
    pub(super) p_next: *mut c_void,
    pub(super) features: [u32; 55],
}

#[repr(C)]
pub(super) struct VkPhysicalDeviceBufferDeviceAddressFeatures {
    pub(super) s_type: u32,
    pub(super) p_next: *mut c_void,
    pub(super) buffer_device_address: u32,
    pub(super) buffer_device_address_capture_replay: u32,
    pub(super) buffer_device_address_multi_device: u32,
}

#[repr(C)]
pub(super) struct VkPhysicalDeviceAccelerationStructureFeaturesKHR {
    pub(super) s_type: u32,
    pub(super) p_next: *mut c_void,
    pub(super) acceleration_structure: u32,
    pub(super) acceleration_structure_capture_replay: u32,
    pub(super) acceleration_structure_indirect_build: u32,
    pub(super) acceleration_structure_host_commands: u32,
    pub(super) descriptor_binding_acceleration_structure_update_after_bind: u32,
}

#[repr(C)]
pub(super) struct VkPhysicalDeviceRayQueryFeaturesKHR {
    pub(super) s_type: u32,
    pub(super) p_next: *mut c_void,
    pub(super) ray_query: u32,
}

#[repr(C)]
#[allow(clippy::struct_field_names)]
pub(super) struct VkPhysicalDeviceMeshShaderFeaturesEXT {
    pub(super) s_type: u32,
    pub(super) p_next: *mut c_void,
    pub(super) task_shader: u32,
    pub(super) mesh_shader: u32,
    pub(super) multiview_mesh_shader: u32,
    pub(super) primitive_fragment_shading_rate_mesh_shader: u32,
    pub(super) mesh_shader_queries: u32,
}

#[repr(C)]
pub(super) struct VkDeviceQueueCreateInfo {
    pub(super) s_type: u32,
    pub(super) p_next: *const c_void,
    pub(super) flags: u32,
    pub(super) queue_family_index: u32,
    pub(super) queue_count: u32,
    pub(super) p_queue_priorities: *const f32,
}

#[repr(C)]
pub(super) struct VkDeviceCreateInfo {
    pub(super) s_type: u32,
    pub(super) p_next: *const c_void,
    pub(super) flags: u32,
    pub(super) queue_create_info_count: u32,
    pub(super) p_queue_create_infos: *const VkDeviceQueueCreateInfo,
    pub(super) enabled_layer_count: u32,
    pub(super) pp_enabled_layer_names: *const *const c_char,
    pub(super) enabled_extension_count: u32,
    pub(super) pp_enabled_extension_names: *const *const c_char,
    pub(super) p_enabled_features: *const c_void,
}

#[repr(C)]
pub(super) struct VkSemaphoreTypeCreateInfo {
    pub(super) s_type: u32,
    pub(super) p_next: *const c_void,
    pub(super) semaphore_type: u32,
    pub(super) initial_value: u64,
}

#[repr(C)]
pub(crate) struct VkSemaphoreCreateInfo {
    pub(crate) s_type: u32,
    pub(crate) p_next: *const c_void,
    pub(crate) flags: u32,
}

#[repr(C)]
pub(super) struct VkFenceCreateInfo {
    pub(super) s_type: u32,
    pub(super) p_next: *const c_void,
    pub(super) flags: u32,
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
pub(super) struct VkWin32SurfaceCreateInfoKHR {
    pub(super) s_type: u32,
    pub(super) p_next: *const c_void,
    pub(super) flags: u32,
    pub(super) hinstance: usize,
    pub(super) hwnd: usize,
}

#[cfg(target_os = "linux")]
#[repr(C)]
pub(super) struct VkXlibSurfaceCreateInfoKHR {
    pub(super) s_type: u32,
    pub(super) p_next: *const c_void,
    pub(super) flags: u32,
    pub(super) dpy: usize,
    pub(super) window: usize,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct VkExtent2D {
    pub(crate) width: u32,
    pub(crate) height: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(super) struct VkSurfaceCapabilitiesKHR {
    pub(super) min_image_count: u32,
    pub(super) max_image_count: u32,
    pub(super) current_extent: VkExtent2D,
    pub(super) min_image_extent: VkExtent2D,
    pub(super) max_image_extent: VkExtent2D,
    pub(super) max_image_array_layers: u32,
    pub(super) supported_transforms: u32,
    pub(super) current_transform: u32,
    pub(super) supported_composite_alpha: u32,
    pub(super) supported_usage_flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(super) struct VkSurfaceFormatKHR {
    pub(super) format: u32,
    pub(super) color_space: u32,
}

#[repr(C)]
pub(super) struct VkSwapchainCreateInfoKHR {
    pub(super) s_type: u32,
    pub(super) p_next: *const c_void,
    pub(super) flags: u32,
    pub(super) surface: VkSurfaceKHR,
    pub(super) min_image_count: u32,
    pub(super) image_format: u32,
    pub(super) image_color_space: u32,
    pub(super) image_extent: VkExtent2D,
    pub(super) image_array_layers: u32,
    pub(super) image_usage: u32,
    pub(super) image_sharing_mode: u32,
    pub(super) queue_family_index_count: u32,
    pub(super) p_queue_family_indices: *const u32,
    pub(super) pre_transform: u32,
    pub(super) composite_alpha: u32,
    pub(super) present_mode: u32,
    pub(super) clipped: u32,
    pub(super) old_swapchain: VkSwapchainKHR,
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
pub(super) struct VkClearColorValue {
    pub(super) float32: [f32; 4],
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

#[repr(C)]
pub(crate) struct VkQueryPoolCreateInfo {
    pub(crate) s_type: u32,
    pub(crate) p_next: *const c_void,
    pub(crate) flags: u32,
    pub(crate) query_type: u32,
    pub(crate) query_count: u32,
    pub(crate) pipeline_statistics: u32,
}
