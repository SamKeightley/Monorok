use std::ffi::c_void;
use std::mem::size_of;
use std::ptr::{addr_of, addr_of_mut, copy_nonoverlapping, null, null_mut};

use monorok_rhi::RhiError;

use crate::vk_hal::imp::{
    VkBuffer, VkBufferCreateInfo, VkCommandBufferBeginInfo, VkDeviceMemory, VkMemoryAllocateInfo,
    VkMemoryRequirements, VkSubmitInfo, STYPE_BUFFER_CREATE_INFO, STYPE_COMMAND_BUFFER_BEGIN_INFO,
    STYPE_MEMORY_ALLOCATE_INFO, STYPE_SUBMIT_INFO, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
    VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, VK_SUCCESS,
};

#[allow(clippy::wildcard_imports)]
use super::*;

impl VulkanHardwareRuntime {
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
}
