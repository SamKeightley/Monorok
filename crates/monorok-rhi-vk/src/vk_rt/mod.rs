//! Hardware Ray Tracing (`VK_KHR_acceleration_structure` + `VK_KHR_ray_query`) `BLAS`/`TLAS`
//! builder and inline RT Core `RayQuery` compute dispatcher (`SPEC.md REN-H06`, `D-014` Solari
//! replacement), plus `vkCmdCopyBufferToImage` RGBA8 swapchain framebuffer upload.

mod as_build;
mod dispatch;
mod present;
use std::ffi::c_void;

use crate::vk_hal::imp::{load_dev_fn, VkBuffer, VkExtent3D, VulkanHardwareRuntime};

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

pub(super) const VK_FORMAT_B8G8R8A8_UNORM: u32 = 44;
pub(super) const VK_FORMAT_B8G8R8A8_SRGB: u32 = 50;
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

pub(super) fn canonical_faceted_cube_mesh() -> crate::GpuRtMeshAsset {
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
}
