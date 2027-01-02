use std::ffi::{c_char, c_void};
use std::mem::{transmute_copy, zeroed};
use std::ptr::{addr_of, addr_of_mut, null, null_mut};

use monorok_rhi::DeviceCapabilities;

use super::loader::{
    close_vulkan_library, cstr_from_bytes, load_inst_fn, lookup_vulkan_entry, open_vulkan_library,
    VkInstanceFns,
};
#[allow(clippy::wildcard_imports)]
use super::types::*;
use super::{
    create_async_queue_state, destroy_async_queue_state, VkSlabPool, VulkanHardwareRuntime,
};

impl VulkanHardwareRuntime {
    #[allow(clippy::too_many_lines)]
    pub(crate) fn try_connect(enable_validation: bool) -> Option<Self> {
        type FnEnumLayers = unsafe extern "system" fn(*mut u32, *mut VkLayerProperties) -> VkResult;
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
            let Some(f2) =
                load_inst_fn::<FnEnumInstExts>(gipa, 0, c"vkEnumerateInstanceExtensionProperties")
            else {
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
        let mut layers: Vec<VkLayerProperties> = vec![unsafe { zeroed() }; layer_count as usize];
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
        if unsafe { create_inst(addr_of!(inst_ci), null(), addr_of_mut!(instance)) } != VK_SUCCESS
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
        let mut qfs: Vec<VkQueueFamilyProperties> = vec![unsafe { zeroed() }; qf_count as usize];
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
            (inst_fns.get_physical_device_memory_properties)(chosen_gpu, addr_of_mut!(mem_props));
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
}
