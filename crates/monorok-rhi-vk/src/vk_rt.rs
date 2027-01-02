//! Hardware Ray Tracing (`VK_KHR_acceleration_structure` + `VK_KHR_ray_query`) `BLAS`/`TLAS`
//! builder and inline RT Core `RayQuery` compute dispatcher (`SPEC.md REN-H06`, `D-014` Solari
//! replacement), plus `vkCmdCopyBufferToImage` RGBA8 swapchain framebuffer upload.

use std::ffi::{c_void, CString};
use std::mem::size_of;
use std::ptr::{addr_of, addr_of_mut, copy_nonoverlapping, null, null_mut};

use monorok_rhi::RhiError;

use crate::vk_hal::imp::{
    load_dev_fn, VkBuffer, VkBufferCreateInfo, VkCommandBufferBeginInfo,
    VkComputePipelineCreateInfo, VkDescriptorBufferInfo, VkDescriptorPoolCreateInfo,
    VkDescriptorPoolSize, VkDescriptorSetAllocateInfo, VkDescriptorSetLayoutBinding,
    VkDescriptorSetLayoutCreateInfo, VkDeviceMemory, VkExtent3D, VkImageMemoryBarrier,
    VkImageSubresourceRange, VkMemoryAllocateInfo, VkMemoryRequirements,
    VkPipelineLayoutCreateInfo, VkPipelineShaderStageCreateInfo, VkSemaphoreWaitInfo,
    VkShaderModuleCreateInfo, VkSubmitInfo, VkTimelineSemaphoreSubmitInfo, VkWriteDescriptorSet,
    VulkanHardwareRuntime, STYPE_BUFFER_CREATE_INFO, STYPE_COMMAND_BUFFER_BEGIN_INFO,
    STYPE_COMPUTE_PIPELINE_CREATE_INFO, STYPE_DESCRIPTOR_POOL_CREATE_INFO,
    STYPE_DESCRIPTOR_SET_ALLOCATE_INFO, STYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
    STYPE_IMAGE_MEMORY_BARRIER, STYPE_MEMORY_ALLOCATE_INFO, STYPE_PIPELINE_LAYOUT_CREATE_INFO,
    STYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, STYPE_SEMAPHORE_WAIT_INFO,
    STYPE_SHADER_MODULE_CREATE_INFO, STYPE_SUBMIT_INFO, STYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO,
    STYPE_WRITE_DESCRIPTOR_SET, VK_ACCESS_TRANSFER_WRITE_BIT, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
    VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
    VK_ERROR_DEVICE_LOST, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_UNDEFINED,
    VK_PIPELINE_BIND_POINT_COMPUTE, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
    VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_SHADER_STAGE_COMPUTE_BIT,
    VK_SUBOPTIMAL_KHR, VK_SUCCESS,
};

pub(crate) type VkAccelerationStructureKHR = u64;

pub(crate) const STYPE_MEMORY_ALLOCATE_FLAGS_INFO: u32 = 1_000_060_000;
pub(crate) const STYPE_BUFFER_DEVICE_ADDRESS_INFO: u32 = 1_000_244_001;
pub(crate) const STYPE_AS_BUILD_GEOMETRY_INFO_KHR: u32 = 1_000_150_000;
pub(crate) const STYPE_AS_DEVICE_ADDRESS_INFO_KHR: u32 = 1_000_150_002;
pub(crate) const STYPE_AS_GEOMETRY_INSTANCES_DATA_KHR: u32 = 1_000_150_004;
pub(crate) const STYPE_AS_GEOMETRY_TRIANGLES_DATA_KHR: u32 = 1_000_150_005;
pub(crate) const STYPE_AS_GEOMETRY_KHR: u32 = 1_000_150_006;
pub(crate) const STYPE_WRITE_DESC_SET_AS_KHR: u32 = 1_000_150_007;
pub(crate) const STYPE_AS_CREATE_INFO_KHR: u32 = 1_000_150_017;
pub(crate) const STYPE_AS_BUILD_SIZES_INFO_KHR: u32 = 1_000_150_020;

pub(crate) const VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT: u32 = 0x0000_0002;
pub(crate) const VK_BUFFER_USAGE_TRANSFER_SRC_BIT: u32 = 0x0000_0001;
pub(crate) const VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT: u32 = 0x0002_0000;
pub(crate) const VK_BUFFER_USAGE_AS_BUILD_INPUT_READ_ONLY_BIT_KHR: u32 = 0x0008_0000;
pub(crate) const VK_BUFFER_USAGE_AS_STORAGE_BIT_KHR: u32 = 0x0010_0000;
pub(crate) const VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR: u32 = 1_000_150_000;

const VK_FORMAT_B8G8R8A8_UNORM: u32 = 44;
const VK_FORMAT_B8G8R8A8_SRGB: u32 = 50;
pub(crate) const VK_FORMAT_R32G32B32_SFLOAT: u32 = 106;
pub(crate) const VK_INDEX_TYPE_UINT32: u32 = 1;
pub(crate) const VK_GEOMETRY_TYPE_TRIANGLES_KHR: u32 = 0;
pub(crate) const VK_GEOMETRY_TYPE_INSTANCES_KHR: u32 = 2;
pub(crate) const VK_GEOMETRY_OPAQUE_BIT_KHR: u32 = 0x0000_0001;
pub(crate) const VK_AS_TYPE_TOP_LEVEL_KHR: u32 = 0;
pub(crate) const VK_AS_TYPE_BOTTOM_LEVEL_KHR: u32 = 1;
pub(crate) const VK_BUILD_AS_ALLOW_UPDATE_BIT_KHR: u32 = 0x0000_0001;
pub(crate) const VK_BUILD_AS_PREFER_FAST_TRACE_BIT_KHR: u32 = 0x0000_0004;
pub(crate) const VK_BUILD_AS_PREFER_FAST_BUILD_BIT_KHR: u32 = 0x0000_0008;
pub(crate) const VK_BUILD_AS_MODE_BUILD_KHR: u32 = 0;
pub(crate) const VK_BUILD_AS_MODE_UPDATE_KHR: u32 = 1;
pub(crate) const VK_AS_BUILD_TYPE_DEVICE_KHR: u32 = 0;
pub(crate) const VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR: u32 = 0x0000_0001;
pub(crate) const VK_GEOMETRY_INSTANCE_FORCE_OPAQUE_BIT_KHR: u32 = 0x0000_0004;
pub(crate) const VK_GEOMETRY_INSTANCE_FORCE_NO_OPAQUE_BIT_KHR: u32 = 0x0000_0008;

#[repr(C)]
pub(crate) struct VkMemoryAllocateFlagsInfo {
    pub(crate) s_type: u32,
    pub(crate) p_next: *const c_void,
    pub(crate) flags: u32,
    pub(crate) device_mask: u32,
}

#[repr(C)]
pub(crate) struct VkBufferDeviceAddressInfo {
    pub(crate) s_type: u32,
    pub(crate) p_next: *const c_void,
    pub(crate) buffer: VkBuffer,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct VkAsBuildRangeInfoKHR {
    pub(crate) primitive_count: u32,
    pub(crate) primitive_offset: u32,
    pub(crate) first_vertex: u32,
    pub(crate) transform_offset: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct VkAsGeometryTrianglesDataKHR {
    pub(crate) s_type: u32,
    pub(crate) p_next: *const c_void,
    pub(crate) vertex_format: u32,
    pub(crate) vertex_data: u64,
    pub(crate) vertex_stride: u64,
    pub(crate) max_vertex: u32,
    pub(crate) index_type: u32,
    pub(crate) index_data: u64,
    pub(crate) transform_data: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct VkAsGeometryInstancesDataKHR {
    pub(crate) s_type: u32,
    pub(crate) p_next: *const c_void,
    pub(crate) array_of_pointers: u32,
    pub(crate) data: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) union VkAsGeometryDataKHR {
    pub(crate) triangles: VkAsGeometryTrianglesDataKHR,
    pub(crate) instances: VkAsGeometryInstancesDataKHR,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct VkAsGeometryKHR {
    pub(crate) s_type: u32,
    pub(crate) p_next: *const c_void,
    pub(crate) geometry_type: u32,
    pub(crate) geometry: VkAsGeometryDataKHR,
    pub(crate) flags: u32,
}

#[repr(C)]
pub(crate) struct VkAsBuildGeometryInfoKHR {
    pub(crate) s_type: u32,
    pub(crate) p_next: *const c_void,
    pub(crate) ty: u32,
    pub(crate) flags: u32,
    pub(crate) mode: u32,
    pub(crate) src_as: VkAccelerationStructureKHR,
    pub(crate) dst_as: VkAccelerationStructureKHR,
    pub(crate) geometry_count: u32,
    pub(crate) p_geometries: *const VkAsGeometryKHR,
    pub(crate) pp_geometries: *const *const VkAsGeometryKHR,
    pub(crate) scratch_data: u64,
}

#[repr(C)]
pub(crate) struct VkAsBuildSizesInfoKHR {
    pub(crate) s_type: u32,
    pub(crate) p_next: *mut c_void,
    pub(crate) acceleration_structure_size: u64,
    pub(crate) update_scratch_size: u64,
    pub(crate) build_scratch_size: u64,
}

#[repr(C)]
pub(crate) struct VkAsCreateInfoKHR {
    pub(crate) s_type: u32,
    pub(crate) p_next: *const c_void,
    pub(crate) create_flags: u32,
    pub(crate) buffer: VkBuffer,
    pub(crate) offset: u64,
    pub(crate) size: u64,
    pub(crate) ty: u32,
    pub(crate) device_address: u64,
}

#[repr(C)]
pub(crate) struct VkAsDeviceAddressInfoKHR {
    pub(crate) s_type: u32,
    pub(crate) p_next: *const c_void,
    pub(crate) acceleration_structure: VkAccelerationStructureKHR,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct VkAsInstanceKHR {
    pub(crate) transform: [[f32; 4]; 3],
    pub(crate) instance_custom_index_and_mask: u32,
    pub(crate) instance_sbt_offset_and_flags: u32,
    pub(crate) acceleration_structure_reference: u64,
}

#[repr(C)]
pub(crate) struct VkWriteDescriptorSetAsKHR {
    pub(crate) s_type: u32,
    pub(crate) p_next: *const c_void,
    pub(crate) acceleration_structure_count: u32,
    pub(crate) p_acceleration_structures: *const VkAccelerationStructureKHR,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct VkImageSubresourceLayers {
    pub(crate) aspect_mask: u32,
    pub(crate) mip_level: u32,
    pub(crate) base_array_layer: u32,
    pub(crate) layer_count: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct VkOffset3D {
    pub(crate) x: i32,
    pub(crate) y: i32,
    pub(crate) z: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct VkBufferImageCopy {
    pub(crate) buffer_offset: u64,
    pub(crate) buffer_row_length: u32,
    pub(crate) buffer_image_height: u32,
    pub(crate) image_subresource: VkImageSubresourceLayers,
    pub(crate) image_offset: VkOffset3D,
    pub(crate) image_extent: VkExtent3D,
}

#[repr(C, align(16))]
#[derive(Clone, Copy)]
pub(crate) struct GpuRtPackedVertex {
    pub(crate) position: [f32; 3],
    pub(crate) u: f32,
    pub(crate) normal: [f32; 3],
    pub(crate) v: f32,
}

#[repr(C, align(16))]
#[derive(Clone, Copy)]
pub(crate) struct GpuRtInstanceMeta {
    pub(crate) normal_row0: [f32; 4],
    pub(crate) normal_row1: [f32; 4],
    pub(crate) normal_row2: [f32; 4],
    pub(crate) first_triangle: u32,
    pub(crate) material_index: u32,
    pub(crate) selection_id: u32,
    pub(crate) pad0: u32,
}

#[inline]
#[allow(clippy::float_cmp)]
pub(crate) fn inverse_transpose_3x3_rows(tr: [[f32; 4]; 3]) -> ([f32; 4], [f32; 4], [f32; 4]) {
    let (a, b, c) = (tr[0][0], tr[0][1], tr[0][2]);
    let (d, e, f) = (tr[1][0], tr[1][1], tr[1][2]);
    let (g, h, i) = (tr[2][0], tr[2][1], tr[2][2]);
    // Fast-path identity & pure-translation 3x4 matrices (`3x3 == I`, skipping 18 muls + div).
    if a == 1.0
        && b == 0.0
        && c == 0.0
        && d == 0.0
        && e == 1.0
        && f == 0.0
        && g == 0.0
        && h == 0.0
        && i == 1.0
    {
        return (
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        );
    }
    let c00 = e * i - f * h;
    let c01 = -(d * i - f * g);
    let c02 = d * h - e * g;
    let c10 = -(b * i - c * h);
    let c11 = a * i - c * g;
    let c12 = -(a * h - b * g);
    let c20 = b * f - c * e;
    let c21 = -(a * f - c * d);
    let c22 = a * e - b * d;
    let det = a * c00 + b * c01 + c * c02;
    if det.abs() < 1e-8 {
        return (
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        );
    }
    let inv_det = 1.0 / det;
    (
        [c00 * inv_det, c01 * inv_det, c02 * inv_det, 0.0],
        [c10 * inv_det, c11 * inv_det, c12 * inv_det, 0.0],
        [c20 * inv_det, c21 * inv_det, c22 * inv_det, 0.0],
    )
}

fn canonical_faceted_cube_mesh() -> crate::GpuRtMeshAsset {
    const FACES: [([[f32; 3]; 4], [f32; 3]); 6] = [
        (
            [
                [-0.5, -0.5, 0.5],
                [0.5, -0.5, 0.5],
                [0.5, 0.5, 0.5],
                [-0.5, 0.5, 0.5],
            ],
            [0.0, 0.0, 1.0],
        ),
        (
            [
                [0.5, -0.5, -0.5],
                [-0.5, -0.5, -0.5],
                [-0.5, 0.5, -0.5],
                [0.5, 0.5, -0.5],
            ],
            [0.0, 0.0, -1.0],
        ),
        (
            [
                [0.5, -0.5, 0.5],
                [0.5, -0.5, -0.5],
                [0.5, 0.5, -0.5],
                [0.5, 0.5, 0.5],
            ],
            [1.0, 0.0, 0.0],
        ),
        (
            [
                [-0.5, -0.5, -0.5],
                [-0.5, -0.5, 0.5],
                [-0.5, 0.5, 0.5],
                [-0.5, 0.5, -0.5],
            ],
            [-1.0, 0.0, 0.0],
        ),
        (
            [
                [-0.5, 0.5, 0.5],
                [0.5, 0.5, 0.5],
                [0.5, 0.5, -0.5],
                [-0.5, 0.5, -0.5],
            ],
            [0.0, 1.0, 0.0],
        ),
        (
            [
                [-0.5, -0.5, -0.5],
                [0.5, -0.5, -0.5],
                [0.5, -0.5, 0.5],
                [-0.5, -0.5, 0.5],
            ],
            [0.0, -1.0, 0.0],
        ),
    ];
    let mut positions = Vec::with_capacity(24);
    let mut normals = Vec::with_capacity(24);
    let mut uvs = Vec::with_capacity(24);
    let mut indices = Vec::with_capacity(36);
    for (quad, n) in FACES {
        let base = positions.len() as u32;
        positions.extend_from_slice(&quad);
        normals.extend_from_slice(&[n; 4]);
        uvs.extend_from_slice(&[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]);
        indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }
    crate::GpuRtMeshAsset {
        positions,
        normals,
        uvs,
        indices,
    }
}

pub(crate) struct RtExtensionFns {
    pub(crate) get_buf_addr:
        unsafe extern "system" fn(usize, *const VkBufferDeviceAddressInfo) -> u64,
    pub(crate) get_build_sizes: unsafe extern "system" fn(
        usize,
        u32,
        *const VkAsBuildGeometryInfoKHR,
        *const u32,
        *mut VkAsBuildSizesInfoKHR,
    ),
    pub(crate) create_as: unsafe extern "system" fn(
        usize,
        *const VkAsCreateInfoKHR,
        *const c_void,
        *mut VkAccelerationStructureKHR,
    ) -> i32,
    pub(crate) destroy_as:
        unsafe extern "system" fn(usize, VkAccelerationStructureKHR, *const c_void),
    pub(crate) get_as_addr:
        unsafe extern "system" fn(usize, *const VkAsDeviceAddressInfoKHR) -> u64,
    pub(crate) cmd_build_as: unsafe extern "system" fn(
        usize,
        u32,
        *const VkAsBuildGeometryInfoKHR,
        *const *const VkAsBuildRangeInfoKHR,
    ),
}

impl VulkanHardwareRuntime {
    pub(crate) fn load_rt_fns(&self) -> Option<RtExtensionFns> {
        if !self.hw_rt_enabled {
            return None;
        }
        let gdpa = self.inst_fns.get_device_proc_addr;
        let dev = self.device;
        // SAFETY: `self.device` was created with `VK_KHR_acceleration_structure`, `VK_KHR_ray_query`,
        // and `bufferDeviceAddress` enabled when `self.hw_rt_enabled` is true.
        unsafe {
            Some(RtExtensionFns {
                get_buf_addr: load_dev_fn(gdpa, dev, c"vkGetBufferDeviceAddress")?,
                get_build_sizes: load_dev_fn(
                    gdpa,
                    dev,
                    c"vkGetAccelerationStructureBuildSizesKHR",
                )?,
                create_as: load_dev_fn(gdpa, dev, c"vkCreateAccelerationStructureKHR")?,
                destroy_as: load_dev_fn(gdpa, dev, c"vkDestroyAccelerationStructureKHR")?,
                get_as_addr: load_dev_fn(gdpa, dev, c"vkGetAccelerationStructureDeviceAddressKHR")?,
                cmd_build_as: load_dev_fn(gdpa, dev, c"vkCmdBuildAccelerationStructuresKHR")?,
            })
        }
    }

    pub(crate) fn create_bda_buffer(
        &self,
        rt: &RtExtensionFns,
        size_bytes: u64,
        usage: u32,
        init_data: Option<&[u8]>,
    ) -> Result<(VkBuffer, VkDeviceMemory, u64), RhiError> {
        let buf_ci = VkBufferCreateInfo {
            s_type: STYPE_BUFFER_CREATE_INFO,
            p_next: null(),
            flags: 0,
            size: size_bytes.max(64),
            usage: usage | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
            sharing_mode: 0,
            queue_family_index_count: 0,
            p_queue_family_indices: null(),
        };
        let mut buf: VkBuffer = 0;
        // SAFETY: `buf_ci` is a valid stack `VkBufferCreateInfo`.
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
        let mem_type = if init_data.is_some() {
            self.find_host_visible_mem_type(reqs.memory_type_bits)
        } else {
            self.find_device_or_host_mem_type(reqs.memory_type_bits)
        };
        let Some(mem_type) = mem_type else {
            // SAFETY: Cleans up `buf`.
            unsafe {
                (self.dev_fns.destroy_buffer)(self.device, buf, null());
            }
            return Err(RhiError::OutOfDeviceMemory);
        };

        let flags_info = VkMemoryAllocateFlagsInfo {
            s_type: STYPE_MEMORY_ALLOCATE_FLAGS_INFO,
            p_next: null(),
            flags: VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT,
            device_mask: 0,
        };
        let alloc_info = VkMemoryAllocateInfo {
            s_type: STYPE_MEMORY_ALLOCATE_INFO,
            p_next: addr_of!(flags_info).cast::<c_void>(),
            allocation_size: reqs.size,
            memory_type_index: mem_type,
        };
        let mut mem: VkDeviceMemory = 0;
        // SAFETY: Allocates BDA-capable memory with `VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT`.
        if unsafe {
            (self.dev_fns.allocate_memory)(
                self.device,
                addr_of!(alloc_info),
                null(),
                addr_of_mut!(mem),
            )
        } != VK_SUCCESS
        {
            // SAFETY: Cleans up `buf`.
            unsafe {
                (self.dev_fns.destroy_buffer)(self.device, buf, null());
            }
            return Err(RhiError::OutOfDeviceMemory);
        }
        // SAFETY: Binds `mem` to `buf` and uploads optional `init_data`.
        unsafe {
            let _ = (self.dev_fns.bind_buffer_memory)(self.device, buf, mem, 0);
            if let Some(bytes) = init_data {
                let mut mapped: *mut c_void = null_mut();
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
        let bda_info = VkBufferDeviceAddressInfo {
            s_type: STYPE_BUFFER_DEVICE_ADDRESS_INFO,
            p_next: null(),
            buffer: buf,
        };
        // SAFETY: Queries GPU 64-bit virtual address for `buf`.
        let addr = unsafe { (rt.get_buf_addr)(self.device, addr_of!(bda_info)) };
        Ok((buf, mem, addr))
    }

    /// Creates a BDA-addressable Vulkan buffer backed by the pooled 64 MiB device slab allocator
    /// (`alloc_pooled_memory`) so 2,000+ per-mesh vertex/index/BLAS buffers never exhaust
    /// Vulkan's `4,096` `vkAllocateMemory` limit (`GPU-005`).
    pub(crate) fn create_pooled_bda_buffer(
        &self,
        rt: &RtExtensionFns,
        size_bytes: u64,
        usage: u32,
        init_data: Option<&[u8]>,
    ) -> Result<(VkBuffer, crate::vk_hal::imp::VkPooledAlloc, u64), RhiError> {
        let buf_ci = VkBufferCreateInfo {
            s_type: STYPE_BUFFER_CREATE_INFO,
            p_next: null(),
            flags: 0,
            size: size_bytes.max(64),
            usage: usage | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
            sharing_mode: 0,
            queue_family_index_count: 0,
            p_queue_family_indices: null(),
        };
        let mut buf: VkBuffer = 0;
        // SAFETY: `buf_ci` is a valid stack `VkBufferCreateInfo`.
        if unsafe {
            (self.dev_fns.create_buffer)(self.device, addr_of!(buf_ci), null(), addr_of_mut!(buf))
        } != VK_SUCCESS
        {
            return Err(RhiError::OutOfDeviceMemory);
        }
        let buf_guard = crate::vk_common::VkBufferGuard::new(self, buf);

        let mut reqs = VkMemoryRequirements::default();
        // SAFETY: Queries memory requirements for `buf`.
        unsafe {
            (self.dev_fns.get_buffer_memory_requirements)(self.device, buf, addr_of_mut!(reqs));
        }
        let host_visible = init_data.is_some();
        let mem_type = if host_visible {
            self.find_host_visible_mem_type(reqs.memory_type_bits)
        } else {
            self.find_device_or_host_mem_type(reqs.memory_type_bits)
        };
        let Some(mem_type) = mem_type else {
            return Err(RhiError::OutOfDeviceMemory);
        };

        let alloc = self.alloc_pooled_memory(reqs, mem_type, true, host_visible, false)?;
        // SAFETY: Binds pooled slab memory at `alloc.offset` and uploads optional `init_data`.
        unsafe {
            if (self.dev_fns.bind_buffer_memory)(self.device, buf, alloc.memory, alloc.offset)
                != VK_SUCCESS
            {
                self.free_pooled_memory(alloc);
                return Err(RhiError::OutOfDeviceMemory);
            }
            if let Some(bytes) = init_data {
                if alloc.host_ptr != 0 {
                    copy_nonoverlapping(bytes.as_ptr(), alloc.host_ptr as *mut u8, bytes.len());
                } else {
                    let mut mapped: *mut c_void = null_mut();
                    if (self.dev_fns.map_memory)(
                        self.device,
                        alloc.memory,
                        alloc.offset,
                        reqs.size,
                        0,
                        addr_of_mut!(mapped),
                    ) == VK_SUCCESS
                        && !mapped.is_null()
                    {
                        copy_nonoverlapping(bytes.as_ptr(), mapped.cast::<u8>(), bytes.len());
                        (self.dev_fns.unmap_memory)(self.device, alloc.memory);
                    }
                }
            }
        }
        let buf = buf_guard.disarm();
        let bda_info = VkBufferDeviceAddressInfo {
            s_type: STYPE_BUFFER_DEVICE_ADDRESS_INFO,
            p_next: null(),
            buffer: buf,
        };
        // SAFETY: Queries GPU 64-bit virtual address for pooled BDA `buf`.
        let addr = unsafe { (rt.get_buf_addr)(self.device, addr_of!(bda_info)) };
        Ok((buf, alloc, addr))
    }

    #[allow(clippy::too_many_lines)]
    pub(crate) fn build_single_as(
        &self,
        rt: &RtExtensionFns,
        as_type: u32,
        geom: &VkAsGeometryKHR,
        prim_count: u32,
    ) -> Result<(VkAccelerationStructureKHR, VkBuffer, VkDeviceMemory, u64), RhiError> {
        let mut build_info = VkAsBuildGeometryInfoKHR {
            s_type: STYPE_AS_BUILD_GEOMETRY_INFO_KHR,
            p_next: null(),
            ty: as_type,
            flags: VK_BUILD_AS_PREFER_FAST_TRACE_BIT_KHR,
            mode: VK_BUILD_AS_MODE_BUILD_KHR,
            src_as: 0,
            dst_as: 0,
            geometry_count: 1,
            p_geometries: addr_of!(*geom),
            pp_geometries: null(),
            scratch_data: 0,
        };
        let mut sizes = VkAsBuildSizesInfoKHR {
            s_type: STYPE_AS_BUILD_SIZES_INFO_KHR,
            p_next: null_mut(),
            acceleration_structure_size: 0,
            update_scratch_size: 0,
            build_scratch_size: 0,
        };
        // SAFETY: Queries driver-required storage and scratch byte sizes for `build_info`.
        unsafe {
            (rt.get_build_sizes)(
                self.device,
                VK_AS_BUILD_TYPE_DEVICE_KHR,
                addr_of!(build_info),
                addr_of!(prim_count),
                addr_of_mut!(sizes),
            );
        }

        let (as_buf, as_mem, _) = self.create_bda_buffer(
            rt,
            sizes.acceleration_structure_size.max(256),
            VK_BUFFER_USAGE_AS_STORAGE_BIT_KHR,
            None,
        )?;
        let as_ci = VkAsCreateInfoKHR {
            s_type: STYPE_AS_CREATE_INFO_KHR,
            p_next: null(),
            create_flags: 0,
            buffer: as_buf,
            offset: 0,
            size: sizes.acceleration_structure_size.max(256),
            ty: as_type,
            device_address: 0,
        };
        let mut accel: VkAccelerationStructureKHR = 0;
        // SAFETY: Creates `VkAccelerationStructureKHR` backed by `as_buf`.
        if unsafe { (rt.create_as)(self.device, addr_of!(as_ci), null(), addr_of_mut!(accel)) }
            != VK_SUCCESS
        {
            return Err(RhiError::BackendInitFailed);
        }

        let (scratch_buf, scratch_mem, scratch_raw_addr) = self.create_bda_buffer(
            rt,
            sizes.build_scratch_size.max(256) + 256,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            None,
        )?;
        build_info.dst_as = accel;
        build_info.scratch_data = (scratch_raw_addr + 255) & !255;

        let range = VkAsBuildRangeInfoKHR {
            primitive_count: prim_count,
            primitive_offset: 0,
            first_vertex: 0,
            transform_offset: 0,
        };
        let range_ptr: *const VkAsBuildRangeInfoKHR = addr_of!(range);

        // SAFETY: Records and synchronously executes GPU BVH construction on `self.queue`.
        unsafe {
            let _ = (self.dev_fns.reset_command_pool)(self.device, self.command_pool, 0);
            let begin = VkCommandBufferBeginInfo {
                s_type: STYPE_COMMAND_BUFFER_BEGIN_INFO,
                p_next: null(),
                flags: VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
                p_inheritance_info: null(),
            };
            let _ = (self.dev_fns.begin_command_buffer)(self.command_buffer, addr_of!(begin));
            (rt.cmd_build_as)(
                self.command_buffer,
                1,
                addr_of!(build_info),
                addr_of!(range_ptr),
            );
            let _ = (self.dev_fns.end_command_buffer)(self.command_buffer);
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
            let _ = (self.dev_fns.queue_submit)(self.queue, 1, addr_of!(submit), 0);
            let _ = (self.dev_fns.queue_wait_idle)(self.queue);
            (self.dev_fns.destroy_buffer)(self.device, scratch_buf, null());
            (self.dev_fns.free_memory)(self.device, scratch_mem, null());
        }

        let addr_info = VkAsDeviceAddressInfoKHR {
            s_type: STYPE_AS_DEVICE_ADDRESS_INFO_KHR,
            p_next: null(),
            acceleration_structure: accel,
        };
        // SAFETY: Queries GPU device address of built acceleration structure.
        let as_addr = unsafe { (rt.get_as_addr)(self.device, addr_of!(addr_info)) };
        Ok((accel, as_buf, as_mem, as_addr))
    }

    #[allow(clippy::too_many_lines, clippy::too_many_arguments)]
    pub(crate) fn execute_hardware_ray_query_pass(
        &mut self,
        spirv_bytes: &[u8],
        entry_point: &str,
        vertices_xyz: &[[f32; 3]],
        indices: &[u32],
        probe_bytes: &[u8],
        probe_count: u32,
        next_timeline_value: u64,
    ) -> Result<Vec<u32>, RhiError> {
        let rt = self.load_rt_fns().ok_or(RhiError::BackendInitFailed)?;
        if spirv_bytes.len() % 4 != 0
            || vertices_xyz.len() < 3
            || indices.len() < 3
            || probe_count == 0
        {
            return Err(RhiError::InvalidDescriptorSlot);
        }

        // SAFETY: `vertices_xyz` and `indices` are contiguous `#[repr(C)]` POD slices.
        let (vtx_bytes, idx_bytes) = unsafe {
            (
                std::slice::from_raw_parts(
                    vertices_xyz.as_ptr().cast::<u8>(),
                    std::mem::size_of_val(vertices_xyz),
                ),
                std::slice::from_raw_parts(
                    indices.as_ptr().cast::<u8>(),
                    std::mem::size_of_val(indices),
                ),
            )
        };
        let (vtx_buf, vtx_mem, vtx_addr) = self.create_bda_buffer(
            &rt,
            vtx_bytes.len() as u64,
            VK_BUFFER_USAGE_AS_BUILD_INPUT_READ_ONLY_BIT_KHR,
            Some(vtx_bytes),
        )?;
        let (idx_buf, idx_mem, idx_addr) = self.create_bda_buffer(
            &rt,
            idx_bytes.len() as u64,
            VK_BUFFER_USAGE_AS_BUILD_INPUT_READ_ONLY_BIT_KHR,
            Some(idx_bytes),
        )?;

        let blas_geom = VkAsGeometryKHR {
            s_type: STYPE_AS_GEOMETRY_KHR,
            p_next: null(),
            geometry_type: VK_GEOMETRY_TYPE_TRIANGLES_KHR,
            geometry: VkAsGeometryDataKHR {
                triangles: VkAsGeometryTrianglesDataKHR {
                    s_type: STYPE_AS_GEOMETRY_TRIANGLES_DATA_KHR,
                    p_next: null(),
                    vertex_format: VK_FORMAT_R32G32B32_SFLOAT,
                    vertex_data: vtx_addr,
                    vertex_stride: 12,
                    max_vertex: (vertices_xyz.len() - 1) as u32,
                    index_type: VK_INDEX_TYPE_UINT32,
                    index_data: idx_addr,
                    transform_data: 0,
                },
            },
            flags: VK_GEOMETRY_OPAQUE_BIT_KHR,
        };
        let (blas, blas_buf, blas_mem, blas_addr) = self.build_single_as(
            &rt,
            VK_AS_TYPE_BOTTOM_LEVEL_KHR,
            &blas_geom,
            (indices.len() / 3) as u32,
        )?;

        let instance = VkAsInstanceKHR {
            transform: [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
            ],
            instance_custom_index_and_mask: 0xFF00_0000,
            instance_sbt_offset_and_flags: VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR
                << 24,
            acceleration_structure_reference: blas_addr,
        };
        // SAFETY: `VkAsInstanceKHR` is a 64-byte `#[repr(C)]` POD struct.
        let inst_bytes = unsafe {
            std::slice::from_raw_parts(
                addr_of!(instance).cast::<u8>(),
                size_of::<VkAsInstanceKHR>(),
            )
        };
        let (inst_buf, inst_mem, inst_addr) = self.create_bda_buffer(
            &rt,
            inst_bytes.len() as u64,
            VK_BUFFER_USAGE_AS_BUILD_INPUT_READ_ONLY_BIT_KHR,
            Some(inst_bytes),
        )?;

        let tlas_geom = VkAsGeometryKHR {
            s_type: STYPE_AS_GEOMETRY_KHR,
            p_next: null(),
            geometry_type: VK_GEOMETRY_TYPE_INSTANCES_KHR,
            geometry: VkAsGeometryDataKHR {
                instances: VkAsGeometryInstancesDataKHR {
                    s_type: STYPE_AS_GEOMETRY_INSTANCES_DATA_KHR,
                    p_next: null(),
                    array_of_pointers: 0,
                    data: inst_addr,
                },
            },
            flags: VK_GEOMETRY_OPAQUE_BIT_KHR,
        };
        let (tlas, tlas_buf, tlas_mem, _) =
            self.build_single_as(&rt, VK_AS_TYPE_TOP_LEVEL_KHR, &tlas_geom, 1)?;

        let results = self.dispatch_ray_query_compute(
            spirv_bytes,
            entry_point,
            tlas,
            probe_bytes,
            probe_count,
            next_timeline_value,
        );

        // SAFETY: Synchronizes GPU and destroys TLAS, BLAS, and geometry buffers.
        unsafe {
            let _ = (self.dev_fns.device_wait_idle)(self.device);
            (rt.destroy_as)(self.device, tlas, null());
            (rt.destroy_as)(self.device, blas, null());
            for (b, m) in [
                (tlas_buf, tlas_mem),
                (inst_buf, inst_mem),
                (blas_buf, blas_mem),
                (idx_buf, idx_mem),
                (vtx_buf, vtx_mem),
            ] {
                (self.dev_fns.destroy_buffer)(self.device, b, null());
                (self.dev_fns.free_memory)(self.device, m, null());
            }
        }
        results
    }

    pub(crate) fn render_hardware_rt_frame(
        &mut self,
        spirv_bytes: &[u8],
        entry_point: &str,
        view_uniform_bytes: &[u8],
        pixel_count: u32,
        instance_transforms_and_ids: &[([[f32; 4]; 3], u32)],
        next_timeline_value: u64,
    ) -> Result<Vec<u8>, RhiError> {
        let cube = canonical_faceted_cube_mesh();
        let materials = [
            crate::GpuRtMaterial {
                base_color: [0.46, 0.50, 0.56, 1.0],
                emissive: [0.0; 3],
                metallic: 0.05,
                roughness: 0.78,
                checker_scale: 0.5,
                pad0: [0.0; 2],
            },
            crate::GpuRtMaterial {
                base_color: [0.86, 0.42, 0.22, 1.0],
                emissive: [0.02, 0.01, 0.0],
                metallic: 0.18,
                roughness: 0.38,
                checker_scale: 0.0,
                pad0: [0.0; 2],
            },
        ];
        let mut scene_instances = Vec::with_capacity(1 + instance_transforms_and_ids.len());
        // Instance 0: checkerboard ground slab (`80m x 0.2m x 80m` centered at `y = -0.1`).
        scene_instances.push(crate::GpuRtMeshInstance::stationary(
            0,
            0,
            0,
            [
                [80.0, 0.0, 0.0, 0.0],
                [0.0, 0.2, 0.0, -0.1],
                [0.0, 0.0, 80.0, 0.0],
            ],
        ));
        for &(tr3x4, custom_id) in instance_transforms_and_ids {
            scene_instances.push(crate::GpuRtMeshInstance::stationary(0, 1, custom_id, tr3x4));
        }
        self.render_hardware_rt_scene(
            spirv_bytes,
            entry_point,
            view_uniform_bytes,
            pixel_count,
            &[cube],
            &materials,
            &scene_instances,
            next_timeline_value,
        )
    }

    #[allow(clippy::too_many_lines, clippy::too_many_arguments)]
    pub(crate) fn render_hardware_rt_scene(
        &mut self,
        spirv_bytes: &[u8],
        entry_point: &str,
        view_uniform_bytes: &[u8],
        pixel_count: u32,
        meshes: &[crate::GpuRtMeshAsset],
        materials: &[crate::GpuRtMaterial],
        instances: &[crate::GpuRtMeshInstance],
        next_timeline_value: u64,
    ) -> Result<Vec<u8>, RhiError> {
        let rt = self.load_rt_fns().ok_or(RhiError::BackendInitFailed)?;
        if spirv_bytes.len() % 4 != 0
            || pixel_count == 0
            || view_uniform_bytes.is_empty()
            || meshes.is_empty()
            || materials.is_empty()
            || instances.is_empty()
        {
            return Err(RhiError::InvalidDescriptorSlot);
        }
        for mesh in meshes {
            if mesh.positions.len() < 3
                || mesh.indices.len() < 3
                || mesh.indices.len() % 3 != 0
                || mesh
                    .indices
                    .iter()
                    .any(|&idx| (idx as usize) >= mesh.positions.len())
            {
                return Err(RhiError::InvalidDescriptorSlot);
            }
        }
        for inst in instances {
            if (inst.mesh_index as usize) >= meshes.len()
                || (inst.material_index as usize) >= materials.len()
            {
                return Err(RhiError::InvalidDescriptorSlot);
            }
        }

        let mut packed_vertices: Vec<GpuRtPackedVertex> = Vec::new();
        let mut packed_triangles: Vec<[u32; 4]> = Vec::new();
        let mut blas_handles: Vec<VkAccelerationStructureKHR> = Vec::with_capacity(meshes.len());
        let mut mesh_bda_allocs: Vec<(VkBuffer, VkDeviceMemory)> =
            Vec::with_capacity(meshes.len() * 3);
        let mut mesh_addrs_and_first_tri: Vec<(u64, u32)> = Vec::with_capacity(meshes.len());

        for mesh in meshes {
            let first_vtx = packed_vertices.len() as u32;
            let first_tri = packed_triangles.len() as u32;
            for (vi, &pos) in mesh.positions.iter().enumerate() {
                let nrm = mesh.normals.get(vi).copied().unwrap_or([0.0, 1.0, 0.0]);
                let uv = mesh.uvs.get(vi).copied().unwrap_or([0.0, 0.0]);
                packed_vertices.push(GpuRtPackedVertex {
                    position: pos,
                    u: uv[0],
                    normal: nrm,
                    v: uv[1],
                });
            }
            for tri in mesh.indices.chunks_exact(3) {
                packed_triangles.push([
                    first_vtx + tri[0],
                    first_vtx + tri[1],
                    first_vtx + tri[2],
                    0,
                ]);
            }

            // SAFETY: `mesh.positions` and `mesh.indices` are contiguous `#[repr(C)]` POD slices.
            let (vtx_bytes, idx_bytes) = unsafe {
                (
                    std::slice::from_raw_parts(
                        mesh.positions.as_ptr().cast::<u8>(),
                        std::mem::size_of_val(mesh.positions.as_slice()),
                    ),
                    std::slice::from_raw_parts(
                        mesh.indices.as_ptr().cast::<u8>(),
                        std::mem::size_of_val(mesh.indices.as_slice()),
                    ),
                )
            };
            let (vtx_buf, vtx_mem, vtx_addr) = self.create_bda_buffer(
                &rt,
                vtx_bytes.len() as u64,
                VK_BUFFER_USAGE_AS_BUILD_INPUT_READ_ONLY_BIT_KHR,
                Some(vtx_bytes),
            )?;
            let (idx_buf, idx_mem, idx_addr) = self.create_bda_buffer(
                &rt,
                idx_bytes.len() as u64,
                VK_BUFFER_USAGE_AS_BUILD_INPUT_READ_ONLY_BIT_KHR,
                Some(idx_bytes),
            )?;
            let blas_geom = VkAsGeometryKHR {
                s_type: STYPE_AS_GEOMETRY_KHR,
                p_next: null(),
                geometry_type: VK_GEOMETRY_TYPE_TRIANGLES_KHR,
                geometry: VkAsGeometryDataKHR {
                    triangles: VkAsGeometryTrianglesDataKHR {
                        s_type: STYPE_AS_GEOMETRY_TRIANGLES_DATA_KHR,
                        p_next: null(),
                        vertex_format: VK_FORMAT_R32G32B32_SFLOAT,
                        vertex_data: vtx_addr,
                        vertex_stride: 12,
                        max_vertex: (mesh.positions.len() - 1) as u32,
                        index_type: VK_INDEX_TYPE_UINT32,
                        index_data: idx_addr,
                        transform_data: 0,
                    },
                },
                flags: VK_GEOMETRY_OPAQUE_BIT_KHR,
            };
            let (blas, blas_buf, blas_mem, blas_addr) = self.build_single_as(
                &rt,
                VK_AS_TYPE_BOTTOM_LEVEL_KHR,
                &blas_geom,
                (mesh.indices.len() / 3) as u32,
            )?;
            blas_handles.push(blas);
            mesh_bda_allocs.push((blas_buf, blas_mem));
            mesh_bda_allocs.push((idx_buf, idx_mem));
            mesh_bda_allocs.push((vtx_buf, vtx_mem));
            mesh_addrs_and_first_tri.push((blas_addr, first_tri));
        }

        let mut vk_instances = Vec::with_capacity(instances.len());
        let mut instance_metas = Vec::with_capacity(instances.len());
        for (inst_slot, inst) in instances.iter().enumerate() {
            let (blas_addr, first_triangle) = mesh_addrs_and_first_tri[inst.mesh_index as usize];
            let (normal_row0, normal_row1, normal_row2) =
                inverse_transpose_3x3_rows(inst.transform_3x4);
            vk_instances.push(VkAsInstanceKHR {
                transform: inst.transform_3x4,
                instance_custom_index_and_mask: 0xFF00_0000 | ((inst_slot as u32) & 0x00FF_FFFF),
                instance_sbt_offset_and_flags:
                    VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR << 24,
                acceleration_structure_reference: blas_addr,
            });
            instance_metas.push(GpuRtInstanceMeta {
                normal_row0,
                normal_row1,
                normal_row2,
                first_triangle,
                material_index: inst.material_index,
                selection_id: inst.custom_id,
                pad0: 0,
            });
        }

        // SAFETY: `vk_instances` is a contiguous `#[repr(C)]` slice of 64-byte `VkAsInstanceKHR` structs.
        let inst_bytes = unsafe {
            std::slice::from_raw_parts(
                vk_instances.as_ptr().cast::<u8>(),
                vk_instances.len() * size_of::<VkAsInstanceKHR>(),
            )
        };
        let (inst_buf, inst_mem, inst_addr) = self.create_bda_buffer(
            &rt,
            inst_bytes.len() as u64,
            VK_BUFFER_USAGE_AS_BUILD_INPUT_READ_ONLY_BIT_KHR,
            Some(inst_bytes),
        )?;
        let tlas_geom = VkAsGeometryKHR {
            s_type: STYPE_AS_GEOMETRY_KHR,
            p_next: null(),
            geometry_type: VK_GEOMETRY_TYPE_INSTANCES_KHR,
            geometry: VkAsGeometryDataKHR {
                instances: VkAsGeometryInstancesDataKHR {
                    s_type: STYPE_AS_GEOMETRY_INSTANCES_DATA_KHR,
                    p_next: null(),
                    array_of_pointers: 0,
                    data: inst_addr,
                },
            },
            flags: VK_GEOMETRY_OPAQUE_BIT_KHR,
        };
        let (tlas, tlas_buf, tlas_mem, _) = self.build_single_as(
            &rt,
            VK_AS_TYPE_TOP_LEVEL_KHR,
            &tlas_geom,
            vk_instances.len() as u32,
        )?;

        // SAFETY: `packed_vertices`, `packed_triangles`, `instance_metas`, and `materials` are
        // contiguous `#[repr(C, align(16))]` POD slices with explicit padding fields.
        let (verts_ssbo, tris_ssbo, metas_ssbo, mats_ssbo) = unsafe {
            (
                std::slice::from_raw_parts(
                    packed_vertices.as_ptr().cast::<u8>(),
                    std::mem::size_of_val(packed_vertices.as_slice()),
                ),
                std::slice::from_raw_parts(
                    packed_triangles.as_ptr().cast::<u8>(),
                    std::mem::size_of_val(packed_triangles.as_slice()),
                ),
                std::slice::from_raw_parts(
                    instance_metas.as_ptr().cast::<u8>(),
                    std::mem::size_of_val(instance_metas.as_slice()),
                ),
                std::slice::from_raw_parts(
                    materials.as_ptr().cast::<u8>(),
                    std::mem::size_of_val(materials),
                ),
            )
        };

        let packed_res = self.dispatch_ray_query_compute_multi(
            spirv_bytes,
            entry_point,
            tlas,
            &[
                view_uniform_bytes,
                verts_ssbo,
                tris_ssbo,
                metas_ssbo,
                mats_ssbo,
            ],
            pixel_count,
            next_timeline_value,
        );

        // SAFETY: Waits for GPU idle and destroys TLAS, per-mesh BLASes, and BDA geometry/instance buffers.
        unsafe {
            let _ = (self.dev_fns.device_wait_idle)(self.device);
            (rt.destroy_as)(self.device, tlas, null());
            for blas in blas_handles {
                (rt.destroy_as)(self.device, blas, null());
            }
            for (b, m) in [(tlas_buf, tlas_mem), (inst_buf, inst_mem)]
                .into_iter()
                .chain(mesh_bda_allocs)
            {
                (self.dev_fns.destroy_buffer)(self.device, b, null());
                (self.dev_fns.free_memory)(self.device, m, null());
            }
        }

        let packed = packed_res?;
        let mut rgba8 = Vec::with_capacity(packed.len() * 4);
        for px in packed {
            rgba8.extend_from_slice(&px.to_le_bytes());
        }
        Ok(rgba8)
    }

    fn dispatch_ray_query_compute(
        &mut self,
        spirv_bytes: &[u8],
        entry_point: &str,
        tlas: VkAccelerationStructureKHR,
        probe_bytes: &[u8],
        probe_count: u32,
        next_timeline_value: u64,
    ) -> Result<Vec<u32>, RhiError> {
        self.dispatch_ray_query_compute_multi(
            spirv_bytes,
            entry_point,
            tlas,
            &[probe_bytes],
            probe_count,
            next_timeline_value,
        )
    }

    #[allow(clippy::too_many_lines)]
    fn dispatch_ray_query_compute_multi(
        &mut self,
        spirv_bytes: &[u8],
        entry_point: &str,
        tlas: VkAccelerationStructureKHR,
        input_buffers: &[&[u8]],
        probe_count: u32,
        requested_timeline: u64,
    ) -> Result<Vec<u32>, RhiError> {
        let next_timeline_value = requested_timeline.max(self.last_signaled_timeline + 1);
        self.last_signaled_timeline = next_timeline_value;
        let spirv_words: Vec<u32> = spirv_bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let entry_c = CString::new(entry_point).map_err(|_| RhiError::BackendInitFailed)?;
        let out_bytes_len = u64::from(probe_count) * 4;
        let mut in_vk_bufs: Vec<(VkBuffer, VkDeviceMemory, u64)> =
            Vec::with_capacity(input_buffers.len());
        for &ib in input_buffers {
            let sz = (ib.len() as u64).max(16);
            let (b, m) =
                self.create_host_buffer(sz, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, Some(ib))?;
            in_vk_bufs.push((b, m, sz));
        }
        let init_out = vec![0xFFu8; out_bytes_len as usize];
        let (out_buf, out_mem) = self.create_host_buffer(
            out_bytes_len,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            Some(&init_out),
        )?;

        let sm_ci = VkShaderModuleCreateInfo {
            s_type: STYPE_SHADER_MODULE_CREATE_INFO,
            p_next: null(),
            flags: 0,
            code_size: spirv_words.len() * 4,
            p_code: spirv_words.as_ptr(),
        };
        let mut shader_mod = 0u64;
        // SAFETY: Valid SPIR-V bytecode word array.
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

        // Binding 0 = TLAS, Binding 1 = input_buffers[0], Binding 2 = out_buf,
        // Bindings 3.. = input_buffers[1..] (`gVertices`, `gTriangles`, `gInstances`, `gMaterials`).
        let mut bindings = vec![
            VkDescriptorSetLayoutBinding {
                binding: 0,
                descriptor_type: VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR,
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
        for extra_idx in 1..in_vk_bufs.len() {
            bindings.push(VkDescriptorSetLayoutBinding {
                binding: (2 + extra_idx) as u32,
                descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                descriptor_count: 1,
                stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
                p_immutable_samplers: null(),
            });
        }
        let storage_desc_count = (1 + in_vk_bufs.len()) as u32;
        let dsl_ci = VkDescriptorSetLayoutCreateInfo {
            s_type: STYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            p_next: null(),
            flags: 0,
            binding_count: bindings.len() as u32,
            p_bindings: bindings.as_ptr(),
        };
        let mut dsl = 0u64;
        let mut pipe_layout = 0u64;
        let mut pipeline = 0u64;
        let mut desc_pool = 0u64;
        let mut desc_set = 0u64;
        // SAFETY: Creates descriptor layout, pipeline layout, RayQuery compute pipeline, and descriptor set.
        let cp_res = unsafe {
            let _ = (self.dev_fns.create_descriptor_set_layout)(
                self.device,
                addr_of!(dsl_ci),
                null(),
                addr_of_mut!(dsl),
            );
            let pl_ci = VkPipelineLayoutCreateInfo {
                s_type: STYPE_PIPELINE_LAYOUT_CREATE_INFO,
                p_next: null(),
                flags: 0,
                set_layout_count: 1,
                p_set_layouts: addr_of!(dsl),
                push_constant_range_count: 0,
                p_push_constant_ranges: null(),
            };
            let _ = (self.dev_fns.create_pipeline_layout)(
                self.device,
                addr_of!(pl_ci),
                null(),
                addr_of_mut!(pipe_layout),
            );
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
            let r = (self.dev_fns.create_compute_pipelines)(
                self.device,
                0,
                1,
                addr_of!(cp_ci),
                null(),
                addr_of_mut!(pipeline),
            );
            let pool_sizes = [
                VkDescriptorPoolSize {
                    ty: VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR,
                    descriptor_count: 1,
                },
                VkDescriptorPoolSize {
                    ty: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                    descriptor_count: storage_desc_count,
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
            let _ = (self.dev_fns.create_descriptor_pool)(
                self.device,
                addr_of!(dp_ci),
                null(),
                addr_of_mut!(desc_pool),
            );
            let ds_ai = VkDescriptorSetAllocateInfo {
                s_type: STYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
                p_next: null(),
                descriptor_pool: desc_pool,
                descriptor_set_count: 1,
                p_set_layouts: addr_of!(dsl),
            };
            let _ = (self.dev_fns.allocate_descriptor_sets)(
                self.device,
                addr_of!(ds_ai),
                addr_of_mut!(desc_set),
            );
            r
        };

        let as_write_ext = VkWriteDescriptorSetAsKHR {
            s_type: STYPE_WRITE_DESC_SET_AS_KHR,
            p_next: null(),
            acceleration_structure_count: 1,
            p_acceleration_structures: addr_of!(tlas),
        };
        let in_buf_infos: Vec<VkDescriptorBufferInfo> = in_vk_bufs
            .iter()
            .map(|&(b, _, sz)| VkDescriptorBufferInfo {
                buffer: b,
                offset: 0,
                range: sz,
            })
            .collect();
        let out_info = VkDescriptorBufferInfo {
            buffer: out_buf,
            offset: 0,
            range: out_bytes_len,
        };
        let mut writes = vec![
            VkWriteDescriptorSet {
                s_type: STYPE_WRITE_DESCRIPTOR_SET,
                p_next: addr_of!(as_write_ext).cast::<c_void>(),
                dst_set: desc_set,
                dst_binding: 0,
                dst_array_element: 0,
                descriptor_count: 1,
                descriptor_type: VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR,
                p_image_info: null(),
                p_buffer_info: null(),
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
                p_buffer_info: addr_of!(in_buf_infos[0]),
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
        for (extra_i, info) in in_buf_infos.iter().enumerate().skip(1) {
            writes.push(VkWriteDescriptorSet {
                s_type: STYPE_WRITE_DESCRIPTOR_SET,
                p_next: null(),
                dst_set: desc_set,
                dst_binding: (2 + extra_i) as u32,
                dst_array_element: 0,
                descriptor_count: 1,
                descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                p_image_info: null(),
                p_buffer_info: addr_of!(*info),
                p_texel_buffer_view: null(),
            });
        }

        let mut results = vec![0u32; probe_count as usize];
        // SAFETY: Updates TLAS + storage buffer descriptors, dispatches hardware RayQuery compute, and reads back results.
        unsafe {
            (self.dev_fns.update_descriptor_sets)(
                self.device,
                writes.len() as u32,
                writes.as_ptr(),
                0,
                null(),
            );
            if cp_res == VK_SUCCESS && pipeline != 0 {
                let _ = (self.dev_fns.reset_command_pool)(self.device, self.command_pool, 0);
                let begin = VkCommandBufferBeginInfo {
                    s_type: STYPE_COMMAND_BUFFER_BEGIN_INFO,
                    p_next: null(),
                    flags: VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
                    p_inheritance_info: null(),
                };
                let _ = (self.dev_fns.begin_command_buffer)(self.command_buffer, addr_of!(begin));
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
                (self.dev_fns.cmd_dispatch)(self.command_buffer, probe_count.div_ceil(64), 1, 1);
                let _ = (self.dev_fns.end_command_buffer)(self.command_buffer);

                let tl_submit = VkTimelineSemaphoreSubmitInfo {
                    s_type: STYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO,
                    p_next: null(),
                    wait_semaphore_value_count: 0,
                    p_wait_semaphore_values: null(),
                    signal_semaphore_value_count: 1,
                    p_signal_semaphore_values: addr_of!(next_timeline_value),
                };
                let submit = VkSubmitInfo {
                    s_type: STYPE_SUBMIT_INFO,
                    p_next: addr_of!(tl_submit).cast::<c_void>(),
                    wait_semaphore_count: 0,
                    p_wait_semaphores: null(),
                    p_wait_dst_stage_mask: null(),
                    command_buffer_count: 1,
                    p_command_buffers: addr_of!(self.command_buffer),
                    signal_semaphore_count: 1,
                    p_signal_semaphores: addr_of!(self.timeline_semaphore),
                };
                let _ = (self.dev_fns.queue_submit)(self.queue, 1, addr_of!(submit), 0);
                let wait = VkSemaphoreWaitInfo {
                    s_type: STYPE_SEMAPHORE_WAIT_INFO,
                    p_next: null(),
                    flags: 0,
                    semaphore_count: 1,
                    p_semaphores: addr_of!(self.timeline_semaphore),
                    p_values: addr_of!(next_timeline_value),
                };
                let _ = (self.dev_fns.wait_semaphores)(self.device, addr_of!(wait), 2_000_000_000);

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
                        probe_count as usize,
                    );
                    (self.dev_fns.unmap_memory)(self.device, out_mem);
                }
            }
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
            for (b, m, _) in in_vk_bufs {
                (self.dev_fns.destroy_buffer)(self.device, b, null());
                (self.dev_fns.free_memory)(self.device, m, null());
            }
            (self.dev_fns.destroy_buffer)(self.device, out_buf, null());
            (self.dev_fns.free_memory)(self.device, out_mem, null());
        }
        if cp_res != VK_SUCCESS {
            return Err(RhiError::BackendInitFailed);
        }
        Ok(results)
    }

    pub(crate) fn present_rgba8_frame(
        &mut self,
        src_w: u32,
        src_h: u32,
        rgba8: &[u8],
        requested_timeline: u64,
    ) -> Result<u64, RhiError> {
        self.present_rgba8_letterboxed(src_w, src_h, rgba8, None, requested_timeline)
    }

    #[allow(clippy::too_many_lines)]
    pub(crate) fn present_rgba8_letterboxed(
        &mut self,
        src_w: u32,
        src_h: u32,
        rgba8: &[u8],
        dst_rect: Option<[u32; 4]>,
        requested_timeline: u64,
    ) -> Result<u64, RhiError> {
        let next_timeline_value = requested_timeline.max(self.last_signaled_timeline + 1);
        self.last_signaled_timeline = next_timeline_value;
        let Some(sc_info) = self.swapchain.as_ref().map(|s| {
            (
                s.extent.width,
                s.extent.height,
                s.image_format,
                s.present_stage_buf,
                s.present_stage_mapped,
                s.present_stage_cap,
            )
        }) else {
            return self.submit_frame(next_timeline_value);
        };
        let (dst_w, dst_h, fmt, stage_buf, stage_mapped, stage_cap) = sc_info;
        let pixel_bytes = (dst_w as usize) * (dst_h as usize) * 4;
        if src_w == 0
            || src_h == 0
            || dst_w == 0
            || dst_h == 0
            || stage_buf == 0
            || stage_mapped == 0
            || stage_cap < pixel_bytes
            || rgba8.len() < (src_w as usize) * (src_h as usize) * 4
        {
            return self.submit_frame(next_timeline_value);
        }

        let swizzle_bgra = fmt == VK_FORMAT_B8G8R8A8_UNORM || fmt == VK_FORMAT_B8G8R8A8_SRGB;
        let [rx, ry, rw, rh] = dst_rect.unwrap_or([0, 0, dst_w, dst_h]);
        let rx_end = rx.saturating_add(rw).min(dst_w);
        let ry_end = ry.saturating_add(rh).min(dst_h);

        // SAFETY: `stage_mapped` points to the swapchain's persistently mapped host-coherent staging
        // buffer of `stage_cap >= pixel_bytes` bytes; previous transfers completed at the end of the prior call.
        let upload: &mut [u8] =
            unsafe { std::slice::from_raw_parts_mut(stage_mapped as *mut u8, pixel_bytes) };

        if src_w == dst_w
            && src_h == dst_h
            && rx == 0
            && ry == 0
            && rw == dst_w
            && rh == dst_h
            && !swizzle_bgra
        {
            upload.copy_from_slice(&rgba8[..pixel_bytes]);
        } else {
            if rx > 0 || ry > 0 || rx_end < dst_w || ry_end < dst_h {
                upload.fill(0);
            }
            if rw > 0 && rh > 0 {
                for y in ry.min(dst_h)..ry_end {
                    let sy = (((u64::from(y - ry) * u64::from(src_h)) / u64::from(rh)) as u32)
                        .min(src_h - 1);
                    let dst_row = (y as usize) * (dst_w as usize) * 4;
                    let src_row = (sy as usize) * (src_w as usize) * 4;
                    if src_w == rw && !swizzle_bgra {
                        let copy_w = (rx_end - rx.min(dst_w)) as usize;
                        let d0 = dst_row + (rx as usize) * 4;
                        upload[d0..d0 + copy_w * 4]
                            .copy_from_slice(&rgba8[src_row..src_row + copy_w * 4]);
                    } else {
                        for x in rx.min(dst_w)..rx_end {
                            let sx = (((u64::from(x - rx) * u64::from(src_w)) / u64::from(rw))
                                as u32)
                                .min(src_w - 1);
                            let s_idx = src_row + (sx as usize) * 4;
                            let d_idx = dst_row + (x as usize) * 4;
                            if swizzle_bgra {
                                upload[d_idx] = rgba8[s_idx + 2];
                                upload[d_idx + 1] = rgba8[s_idx + 1];
                                upload[d_idx + 2] = rgba8[s_idx];
                                upload[d_idx + 3] = 255;
                            } else {
                                upload[d_idx..d_idx + 4].copy_from_slice(&rgba8[s_idx..s_idx + 4]);
                            }
                        }
                    }
                }
            }
        }

        let (Some(sc), Some(acquire_fn)) =
            (self.swapchain.as_ref(), self.dev_fns.acquire_next_image_khr)
        else {
            return Err(RhiError::BackendInitFailed);
        };

        let mut img_idx = 0u32;
        // SAFETY: Acquires swapchain image and blits `stage_buf` via `vkCmdCopyBufferToImage`.
        let acq_res = unsafe {
            let _ = (self.dev_fns.reset_command_pool)(self.device, self.command_pool, 0);
            let begin = VkCommandBufferBeginInfo {
                s_type: STYPE_COMMAND_BUFFER_BEGIN_INFO,
                p_next: null(),
                flags: VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
                p_inheritance_info: null(),
            };
            let _ = (self.dev_fns.begin_command_buffer)(self.command_buffer, addr_of!(begin));
            acquire_fn(
                self.device,
                sc.swapchain,
                1_000_000_000,
                0,
                sc.acquire_fence,
                addr_of_mut!(img_idx),
            )
        };

        let mut present_sem = 0u64;
        let mut acquired = None;
        if acq_res == VK_SUCCESS || acq_res == VK_SUBOPTIMAL_KHR {
            if acq_res == VK_SUBOPTIMAL_KHR {
                sc.mark_out_of_date();
            }
            let img = sc.images[img_idx as usize];
            present_sem = sc.next_present_semaphore();
            acquired = Some(img_idx);
            let range = VkImageSubresourceRange {
                aspect_mask: VK_IMAGE_ASPECT_COLOR_BIT,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            };
            let to_dst = VkImageMemoryBarrier {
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
            let copy_region = VkBufferImageCopy {
                buffer_offset: 0,
                buffer_row_length: 0,
                buffer_image_height: 0,
                image_subresource: VkImageSubresourceLayers {
                    aspect_mask: VK_IMAGE_ASPECT_COLOR_BIT,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                },
                image_offset: VkOffset3D { x: 0, y: 0, z: 0 },
                image_extent: VkExtent3D {
                    width: dst_w,
                    height: dst_h,
                    depth: 1,
                },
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
            // SAFETY: Waits on acquire fence, transitions swapchain image, copies RGBA8/BGRA8 buffer, transitions to PRESENT_SRC_KHR.
            unsafe {
                let _ = (self.dev_fns.wait_for_fences)(
                    self.device,
                    1,
                    addr_of!(sc.acquire_fence),
                    1,
                    1_000_000_000,
                );
                let _ = (self.dev_fns.reset_fences)(self.device, 1, addr_of!(sc.acquire_fence));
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
                    addr_of!(to_dst),
                );
                (self.dev_fns.cmd_copy_buffer_to_image)(
                    self.command_buffer,
                    stage_buf,
                    img,
                    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                    1,
                    addr_of!(copy_region),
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
        }

        // SAFETY: Submits, presents, waits for timeline completion, and frees `stage_buf`.
        let res = unsafe {
            let _ = (self.dev_fns.end_command_buffer)(self.command_buffer);
            let sig_sems = [self.timeline_semaphore, present_sem];
            let sig_vals = [next_timeline_value, 0u64];
            let sig_count = if acquired.is_some() { 2u32 } else { 1u32 };
            let tl_submit = VkTimelineSemaphoreSubmitInfo {
                s_type: STYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO,
                p_next: null(),
                wait_semaphore_value_count: 0,
                p_wait_semaphore_values: null(),
                signal_semaphore_value_count: sig_count,
                p_signal_semaphore_values: sig_vals.as_ptr(),
            };
            let submit = VkSubmitInfo {
                s_type: STYPE_SUBMIT_INFO,
                p_next: addr_of!(tl_submit).cast::<c_void>(),
                wait_semaphore_count: 0,
                p_wait_semaphores: null(),
                p_wait_dst_stage_mask: null(),
                command_buffer_count: 1,
                p_command_buffers: addr_of!(self.command_buffer),
                signal_semaphore_count: sig_count,
                p_signal_semaphores: sig_sems.as_ptr(),
            };
            let sr = (self.dev_fns.queue_submit)(self.queue, 1, addr_of!(submit), 0);
            if let (Some(idx), Some(sc_ref), Some(pres_fn)) = (
                acquired,
                self.swapchain.as_ref(),
                self.dev_fns.queue_present_khr,
            ) {
                let pi = crate::vk_hal::imp::VkPresentInfoKHR {
                    s_type: crate::vk_hal::imp::STYPE_PRESENT_INFO_KHR,
                    p_next: null(),
                    wait_semaphore_count: 1,
                    p_wait_semaphores: addr_of!(present_sem),
                    swapchain_count: 1,
                    p_swapchains: addr_of!(sc_ref.swapchain),
                    p_image_indices: addr_of!(idx),
                    p_results: null_mut(),
                };
                let _ = pres_fn(self.queue, addr_of!(pi));
                let _ = (self.dev_fns.queue_wait_idle)(self.queue);
            }
            let wait = VkSemaphoreWaitInfo {
                s_type: STYPE_SEMAPHORE_WAIT_INFO,
                p_next: null(),
                flags: 0,
                semaphore_count: 1,
                p_semaphores: addr_of!(self.timeline_semaphore),
                p_values: addr_of!(next_timeline_value),
            };
            let _ = (self.dev_fns.wait_semaphores)(self.device, addr_of!(wait), 1_000_000_000);
            if sr == VK_ERROR_DEVICE_LOST {
                Err(RhiError::DeviceLost)
            } else if sr != VK_SUCCESS {
                Err(RhiError::BackendInitFailed)
            } else {
                Ok(next_timeline_value)
            }
        };
        res
    }

    /// Builds hardware `BLAS`es + `TLAS` over `meshes`/`instances` and dispatches the unified
    /// `csEvaluateWaveFieldProbes` (`VK_KHR_ray_query`) compute kernel on RT Cores (`REN-H10`, `AUD-011`).
    #[allow(clippy::too_many_lines)]
    pub(crate) fn evaluate_wave_field_probes(
        &mut self,
        spirv_bytes: &[u8],
        meshes: &[crate::GpuRtMeshAsset],
        instances: &[crate::GpuRtMeshInstance],
        queries: &[monorok_rhi::GpuWaveProbeQuery],
        next_timeline_value: u64,
    ) -> Result<Vec<monorok_rhi::GpuWaveProbeResult>, RhiError> {
        let rt = self.load_rt_fns().ok_or(RhiError::BackendInitFailed)?;
        if spirv_bytes.len() % 4 != 0
            || meshes.is_empty()
            || instances.is_empty()
            || queries.is_empty()
        {
            return Err(RhiError::InvalidDescriptorSlot);
        }
        for mesh in meshes {
            if mesh.positions.len() < 3
                || mesh.indices.len() < 3
                || mesh.indices.len() % 3 != 0
                || mesh
                    .indices
                    .iter()
                    .any(|&idx| (idx as usize) >= mesh.positions.len())
            {
                return Err(RhiError::InvalidDescriptorSlot);
            }
        }
        for inst in instances {
            if (inst.mesh_index as usize) >= meshes.len() {
                return Err(RhiError::InvalidDescriptorSlot);
            }
        }

        let mut packed_vertices: Vec<GpuRtPackedVertex> = Vec::new();
        let mut packed_triangles: Vec<[u32; 4]> = Vec::new();
        let mut blas_handles: Vec<VkAccelerationStructureKHR> = Vec::with_capacity(meshes.len());
        let mut mesh_bda_allocs: Vec<(VkBuffer, VkDeviceMemory)> =
            Vec::with_capacity(meshes.len() * 3);
        let mut mesh_addrs_and_first_tri: Vec<(u64, u32)> = Vec::with_capacity(meshes.len());

        for mesh in meshes {
            let first_vtx = packed_vertices.len() as u32;
            let first_tri = packed_triangles.len() as u32;
            for (vi, &pos) in mesh.positions.iter().enumerate() {
                let nrm = mesh.normals.get(vi).copied().unwrap_or([0.0, 1.0, 0.0]);
                let uv = mesh.uvs.get(vi).copied().unwrap_or([0.0, 0.0]);
                packed_vertices.push(GpuRtPackedVertex {
                    position: pos,
                    u: uv[0],
                    normal: nrm,
                    v: uv[1],
                });
            }
            for tri in mesh.indices.chunks_exact(3) {
                packed_triangles.push([
                    first_vtx + tri[0],
                    first_vtx + tri[1],
                    first_vtx + tri[2],
                    0,
                ]);
            }
            // SAFETY: `mesh.positions` and `mesh.indices` are contiguous `#[repr(C)]` POD slices.
            let (vtx_bytes, idx_bytes) = unsafe {
                (
                    std::slice::from_raw_parts(
                        mesh.positions.as_ptr().cast::<u8>(),
                        std::mem::size_of_val(mesh.positions.as_slice()),
                    ),
                    std::slice::from_raw_parts(
                        mesh.indices.as_ptr().cast::<u8>(),
                        std::mem::size_of_val(mesh.indices.as_slice()),
                    ),
                )
            };
            let (vtx_buf, vtx_mem, vtx_addr) = self.create_bda_buffer(
                &rt,
                vtx_bytes.len() as u64,
                VK_BUFFER_USAGE_AS_BUILD_INPUT_READ_ONLY_BIT_KHR,
                Some(vtx_bytes),
            )?;
            let (idx_buf, idx_mem, idx_addr) = self.create_bda_buffer(
                &rt,
                idx_bytes.len() as u64,
                VK_BUFFER_USAGE_AS_BUILD_INPUT_READ_ONLY_BIT_KHR,
                Some(idx_bytes),
            )?;
            let blas_geom = VkAsGeometryKHR {
                s_type: STYPE_AS_GEOMETRY_KHR,
                p_next: null(),
                geometry_type: VK_GEOMETRY_TYPE_TRIANGLES_KHR,
                geometry: VkAsGeometryDataKHR {
                    triangles: VkAsGeometryTrianglesDataKHR {
                        s_type: STYPE_AS_GEOMETRY_TRIANGLES_DATA_KHR,
                        p_next: null(),
                        vertex_format: VK_FORMAT_R32G32B32_SFLOAT,
                        vertex_data: vtx_addr,
                        vertex_stride: 12,
                        max_vertex: (mesh.positions.len() - 1) as u32,
                        index_type: VK_INDEX_TYPE_UINT32,
                        index_data: idx_addr,
                        transform_data: 0,
                    },
                },
                flags: VK_GEOMETRY_OPAQUE_BIT_KHR,
            };
            let (blas, blas_buf, blas_mem, blas_addr) = self.build_single_as(
                &rt,
                VK_AS_TYPE_BOTTOM_LEVEL_KHR,
                &blas_geom,
                (mesh.indices.len() / 3) as u32,
            )?;
            blas_handles.push(blas);
            mesh_bda_allocs.push((blas_buf, blas_mem));
            mesh_bda_allocs.push((idx_buf, idx_mem));
            mesh_bda_allocs.push((vtx_buf, vtx_mem));
            mesh_addrs_and_first_tri.push((blas_addr, first_tri));
        }

        let mut vk_instances = Vec::with_capacity(instances.len());
        let mut instance_metas = Vec::with_capacity(instances.len());
        for (inst_slot, inst) in instances.iter().enumerate() {
            let (blas_addr, first_triangle) = mesh_addrs_and_first_tri[inst.mesh_index as usize];
            let (normal_row0, normal_row1, normal_row2) =
                inverse_transpose_3x3_rows(inst.transform_3x4);
            vk_instances.push(VkAsInstanceKHR {
                transform: inst.transform_3x4,
                instance_custom_index_and_mask: 0xFF00_0000 | ((inst_slot as u32) & 0x00FF_FFFF),
                instance_sbt_offset_and_flags:
                    VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR << 24,
                acceleration_structure_reference: blas_addr,
            });
            instance_metas.push(GpuRtInstanceMeta {
                normal_row0,
                normal_row1,
                normal_row2,
                first_triangle,
                material_index: inst.material_index,
                selection_id: inst.custom_id,
                pad0: 0,
            });
        }

        // SAFETY: `vk_instances` is a contiguous `#[repr(C)]` slice of 64-byte `VkAsInstanceKHR` structs.
        let inst_bytes = unsafe {
            std::slice::from_raw_parts(
                vk_instances.as_ptr().cast::<u8>(),
                vk_instances.len() * size_of::<VkAsInstanceKHR>(),
            )
        };
        let (inst_buf, inst_mem, inst_addr) = self.create_bda_buffer(
            &rt,
            inst_bytes.len() as u64,
            VK_BUFFER_USAGE_AS_BUILD_INPUT_READ_ONLY_BIT_KHR,
            Some(inst_bytes),
        )?;
        let tlas_geom = VkAsGeometryKHR {
            s_type: STYPE_AS_GEOMETRY_KHR,
            p_next: null(),
            geometry_type: VK_GEOMETRY_TYPE_INSTANCES_KHR,
            geometry: VkAsGeometryDataKHR {
                instances: VkAsGeometryInstancesDataKHR {
                    s_type: STYPE_AS_GEOMETRY_INSTANCES_DATA_KHR,
                    p_next: null(),
                    array_of_pointers: 0,
                    data: inst_addr,
                },
            },
            flags: VK_GEOMETRY_OPAQUE_BIT_KHR,
        };
        let (tlas, tlas_buf, tlas_mem, _) = self.build_single_as(
            &rt,
            VK_AS_TYPE_TOP_LEVEL_KHR,
            &tlas_geom,
            vk_instances.len() as u32,
        )?;

        // SAFETY: `queries`, `packed_vertices`, `packed_triangles`, and `instance_metas` are `#[repr(C, align(16))]` POD slices.
        let (q_ssbo, verts_ssbo, tris_ssbo, metas_ssbo) = unsafe {
            (
                std::slice::from_raw_parts(
                    queries.as_ptr().cast::<u8>(),
                    std::mem::size_of_val(queries),
                ),
                std::slice::from_raw_parts(
                    packed_vertices.as_ptr().cast::<u8>(),
                    std::mem::size_of_val(packed_vertices.as_slice()),
                ),
                std::slice::from_raw_parts(
                    packed_triangles.as_ptr().cast::<u8>(),
                    std::mem::size_of_val(packed_triangles.as_slice()),
                ),
                std::slice::from_raw_parts(
                    instance_metas.as_ptr().cast::<u8>(),
                    std::mem::size_of_val(instance_metas.as_slice()),
                ),
            )
        };

        let out_words_res = self.dispatch_ray_query_compute_multi(
            spirv_bytes,
            "csEvaluateWaveFieldProbes",
            tlas,
            &[q_ssbo, verts_ssbo, tris_ssbo, metas_ssbo],
            (queries.len() * 16) as u32,
            next_timeline_value,
        );

        // SAFETY: Drains GPU idle and releases temporary TLAS, BLASes, and BDA buffers.
        unsafe {
            let _ = (self.dev_fns.device_wait_idle)(self.device);
            (rt.destroy_as)(self.device, tlas, null());
            for blas in blas_handles {
                (rt.destroy_as)(self.device, blas, null());
            }
            for (b, m) in [(tlas_buf, tlas_mem), (inst_buf, inst_mem)]
                .into_iter()
                .chain(mesh_bda_allocs)
            {
                (self.dev_fns.destroy_buffer)(self.device, b, null());
                (self.dev_fns.free_memory)(self.device, m, null());
            }
        }

        let words = out_words_res?;
        let mut results = Vec::with_capacity(queries.len());
        for chunk in words.chunks_exact(16) {
            let mut arr = [0u32; 16];
            arr.copy_from_slice(chunk);
            results.push(monorok_rhi::GpuWaveProbeResult::from_u32_words(&arr));
        }
        Ok(results)
    }
}
