//! Vulkan 1.3 ray-tracing bottom-level acceleration structure (`BLAS`) preparation and build helpers
//! (`REN-H05`, `REN-H06`).

use std::ptr::{addr_of, addr_of_mut, null, null_mut};

use monorok_rhi::RhiError;

use crate::vk_hal::imp::{
    VkBuffer, VkCommandBufferBeginInfo, VkPooledAlloc, VkSubmitInfo, VulkanHardwareRuntime,
    STYPE_COMMAND_BUFFER_BEGIN_INFO, STYPE_SUBMIT_INFO, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
    VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, VK_SUCCESS,
};
use crate::vk_rt::{
    RtExtensionFns, VkAccelerationStructureKHR, VkAsBuildGeometryInfoKHR, VkAsBuildRangeInfoKHR,
    VkAsBuildSizesInfoKHR, VkAsCreateInfoKHR, VkAsDeviceAddressInfoKHR, VkAsGeometryDataKHR,
    VkAsGeometryKHR, VkAsGeometryTrianglesDataKHR, STYPE_AS_BUILD_GEOMETRY_INFO_KHR,
    STYPE_AS_BUILD_SIZES_INFO_KHR, STYPE_AS_CREATE_INFO_KHR, STYPE_AS_DEVICE_ADDRESS_INFO_KHR,
    STYPE_AS_GEOMETRY_KHR, STYPE_AS_GEOMETRY_TRIANGLES_DATA_KHR, VK_AS_BUILD_TYPE_DEVICE_KHR,
    VK_AS_TYPE_BOTTOM_LEVEL_KHR, VK_BUFFER_USAGE_AS_BUILD_INPUT_READ_ONLY_BIT_KHR,
    VK_BUFFER_USAGE_AS_STORAGE_BIT_KHR, VK_BUILD_AS_ALLOW_UPDATE_BIT_KHR,
    VK_BUILD_AS_MODE_BUILD_KHR, VK_BUILD_AS_PREFER_FAST_BUILD_BIT_KHR,
    VK_BUILD_AS_PREFER_FAST_TRACE_BIT_KHR, VK_FORMAT_R32G32B32_SFLOAT, VK_GEOMETRY_OPAQUE_BIT_KHR,
    VK_GEOMETRY_TYPE_TRIANGLES_KHR, VK_INDEX_TYPE_UINT32,
};
use crate::GpuRtMeshAsset;

pub(crate) struct PersistentBlasEntry {
    pub(crate) blas: VkAccelerationStructureKHR,
    pub(crate) blas_buf: VkBuffer,
    pub(crate) blas_alloc: VkPooledAlloc,
    pub(crate) blas_addr: u64,
    pub(crate) vtx_buf: VkBuffer,
    pub(crate) vtx_alloc: VkPooledAlloc,
    pub(crate) vtx_addr: u64,
    pub(crate) idx_buf: VkBuffer,
    pub(crate) idx_alloc: VkPooledAlloc,
    pub(crate) idx_addr: u64,
    pub(crate) build_scratch_size: u64,
    pub(crate) update_scratch_size: u64,
    pub(crate) first_vtx: u32,
    pub(crate) first_tri: u32,
    pub(crate) vertex_count: u32,
    pub(crate) prim_count: u32,
    pub(crate) deformable: bool,
    pub(crate) uvs: Vec<[f32; 2]>,
}

pub(crate) struct UnbuiltBlasBuildDesc {
    pub(crate) blas: VkAccelerationStructureKHR,
    pub(crate) vtx_addr: u64,
    pub(crate) idx_addr: u64,
    pub(crate) vertex_count: u32,
    pub(crate) prim_count: u32,
    pub(crate) deformable: bool,
    pub(crate) opaque_geometry: bool,
    pub(crate) build_scratch_size: u64,
}

#[allow(clippy::too_many_lines)]
pub(crate) fn prepare_unbuilt_persistent_blas_ex(
    hw: &VulkanHardwareRuntime,
    rt: &RtExtensionFns,
    mesh: &GpuRtMeshAsset,
    deformable: bool,
    opaque_geometry: bool,
    first_vtx: u32,
    first_tri: u32,
) -> Result<(PersistentBlasEntry, UnbuiltBlasBuildDesc), RhiError> {
    if mesh.positions.len() < 3 || mesh.indices.len() < 3 || mesh.indices.len() % 3 != 0 {
        return Err(RhiError::InvalidDescriptorSlot);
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
    let vtx_usage = if deformable {
        VK_BUFFER_USAGE_AS_BUILD_INPUT_READ_ONLY_BIT_KHR
            | VK_BUFFER_USAGE_TRANSFER_DST_BIT
            | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
    } else {
        VK_BUFFER_USAGE_AS_BUILD_INPUT_READ_ONLY_BIT_KHR
    };
    let (vtx_buf, vtx_alloc, vtx_addr) =
        hw.create_pooled_bda_buffer(rt, vtx_bytes.len() as u64, vtx_usage, Some(vtx_bytes))?;
    let (idx_buf, idx_alloc, idx_addr) = match hw.create_pooled_bda_buffer(
        rt,
        idx_bytes.len() as u64,
        VK_BUFFER_USAGE_AS_BUILD_INPUT_READ_ONLY_BIT_KHR,
        Some(idx_bytes),
    ) {
        Ok(res) => res,
        Err(err) => {
            // SAFETY: Releases `vtx_buf` and pooled allocation on error.
            unsafe {
                (hw.dev_fns.destroy_buffer)(hw.device, vtx_buf, null());
            }
            hw.free_pooled_memory(vtx_alloc);
            return Err(err);
        }
    };

    let prim_count = (mesh.indices.len() / 3) as u32;
    let geom = VkAsGeometryKHR {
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
        flags: if opaque_geometry {
            VK_GEOMETRY_OPAQUE_BIT_KHR
        } else {
            0
        },
    };
    let build_flags = if deformable {
        VK_BUILD_AS_ALLOW_UPDATE_BIT_KHR | VK_BUILD_AS_PREFER_FAST_BUILD_BIT_KHR
    } else {
        VK_BUILD_AS_PREFER_FAST_TRACE_BIT_KHR
    };
    let build_info = VkAsBuildGeometryInfoKHR {
        s_type: STYPE_AS_BUILD_GEOMETRY_INFO_KHR,
        p_next: null(),
        ty: VK_AS_TYPE_BOTTOM_LEVEL_KHR,
        flags: build_flags,
        mode: VK_BUILD_AS_MODE_BUILD_KHR,
        src_as: 0,
        dst_as: 0,
        geometry_count: 1,
        p_geometries: addr_of!(geom),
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
    // SAFETY: Queries BLAS storage + build/update scratch sizes on `hw.device`.
    unsafe {
        (rt.get_build_sizes)(
            hw.device,
            VK_AS_BUILD_TYPE_DEVICE_KHR,
            addr_of!(build_info),
            addr_of!(prim_count),
            addr_of_mut!(sizes),
        );
    }

    let (blas_buf, blas_alloc, _) = match hw.create_pooled_bda_buffer(
        rt,
        sizes.acceleration_structure_size.max(256),
        VK_BUFFER_USAGE_AS_STORAGE_BIT_KHR,
        None,
    ) {
        Ok(res) => res,
        Err(err) => {
            // SAFETY: Releases `vtx_buf`/`idx_buf` and their pooled allocations on error.
            unsafe {
                (hw.dev_fns.destroy_buffer)(hw.device, vtx_buf, null());
                (hw.dev_fns.destroy_buffer)(hw.device, idx_buf, null());
            }
            hw.free_pooled_memory(vtx_alloc);
            hw.free_pooled_memory(idx_alloc);
            return Err(err);
        }
    };
    let as_ci = VkAsCreateInfoKHR {
        s_type: STYPE_AS_CREATE_INFO_KHR,
        p_next: null(),
        create_flags: 0,
        buffer: blas_buf,
        offset: 0,
        size: sizes.acceleration_structure_size.max(256),
        ty: VK_AS_TYPE_BOTTOM_LEVEL_KHR,
        device_address: 0,
    };
    let mut blas: VkAccelerationStructureKHR = 0;
    // SAFETY: Creates `VkAccelerationStructureKHR` handle without submitting or stalling `hw.queue`.
    unsafe {
        if (rt.create_as)(hw.device, addr_of!(as_ci), null(), addr_of_mut!(blas)) != VK_SUCCESS {
            (hw.dev_fns.destroy_buffer)(hw.device, blas_buf, null());
            (hw.dev_fns.destroy_buffer)(hw.device, vtx_buf, null());
            (hw.dev_fns.destroy_buffer)(hw.device, idx_buf, null());
            hw.free_pooled_memory(blas_alloc);
            hw.free_pooled_memory(vtx_alloc);
            hw.free_pooled_memory(idx_alloc);
            return Err(RhiError::BackendInitFailed);
        }
    }
    let addr_info = VkAsDeviceAddressInfoKHR {
        s_type: STYPE_AS_DEVICE_ADDRESS_INFO_KHR,
        p_next: null(),
        acceleration_structure: blas,
    };
    // SAFETY: Queries GPU virtual address of newly created `BLAS` handle.
    let blas_addr = unsafe { (rt.get_as_addr)(hw.device, addr_of!(addr_info)) };
    let uvs: Vec<[f32; 2]> = (0..mesh.positions.len())
        .map(|i| mesh.uvs.get(i).copied().unwrap_or([0.0, 0.0]))
        .collect();
    let build_scratch_size = sizes.build_scratch_size.max(256);

    Ok((
        PersistentBlasEntry {
            blas,
            blas_buf,
            blas_alloc,
            blas_addr,
            vtx_buf,
            vtx_alloc,
            vtx_addr,
            idx_buf,
            idx_alloc,
            idx_addr,
            build_scratch_size,
            update_scratch_size: sizes.update_scratch_size.max(256),
            first_vtx,
            first_tri,
            vertex_count: mesh.positions.len() as u32,
            prim_count,
            deformable,
            uvs,
        },
        UnbuiltBlasBuildDesc {
            blas,
            vtx_addr,
            idx_addr,
            vertex_count: mesh.positions.len() as u32,
            prim_count,
            deformable,
            opaque_geometry,
            build_scratch_size,
        },
    ))
}

#[allow(dead_code, clippy::too_many_lines)]
pub(crate) fn build_persistent_blas_ex(
    hw: &VulkanHardwareRuntime,
    rt: &RtExtensionFns,
    mesh: &GpuRtMeshAsset,
    deformable: bool,
    opaque_geometry: bool,
    first_vtx: u32,
    first_tri: u32,
) -> Result<PersistentBlasEntry, RhiError> {
    if mesh.positions.len() < 3 || mesh.indices.len() < 3 || mesh.indices.len() % 3 != 0 {
        return Err(RhiError::InvalidDescriptorSlot);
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
    let vtx_usage = if deformable {
        VK_BUFFER_USAGE_AS_BUILD_INPUT_READ_ONLY_BIT_KHR
            | VK_BUFFER_USAGE_TRANSFER_DST_BIT
            | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
    } else {
        VK_BUFFER_USAGE_AS_BUILD_INPUT_READ_ONLY_BIT_KHR
    };
    let (vtx_buf, vtx_alloc, vtx_addr) =
        hw.create_pooled_bda_buffer(rt, vtx_bytes.len() as u64, vtx_usage, Some(vtx_bytes))?;
    let (idx_buf, idx_alloc, idx_addr) = hw.create_pooled_bda_buffer(
        rt,
        idx_bytes.len() as u64,
        VK_BUFFER_USAGE_AS_BUILD_INPUT_READ_ONLY_BIT_KHR,
        Some(idx_bytes),
    )?;

    let prim_count = (mesh.indices.len() / 3) as u32;
    let geom = VkAsGeometryKHR {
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
        flags: if opaque_geometry {
            VK_GEOMETRY_OPAQUE_BIT_KHR
        } else {
            0
        },
    };
    let build_flags = if deformable {
        VK_BUILD_AS_ALLOW_UPDATE_BIT_KHR | VK_BUILD_AS_PREFER_FAST_BUILD_BIT_KHR
    } else {
        VK_BUILD_AS_PREFER_FAST_TRACE_BIT_KHR
    };
    let mut build_info = VkAsBuildGeometryInfoKHR {
        s_type: STYPE_AS_BUILD_GEOMETRY_INFO_KHR,
        p_next: null(),
        ty: VK_AS_TYPE_BOTTOM_LEVEL_KHR,
        flags: build_flags,
        mode: VK_BUILD_AS_MODE_BUILD_KHR,
        src_as: 0,
        dst_as: 0,
        geometry_count: 1,
        p_geometries: addr_of!(geom),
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
    // SAFETY: Queries BLAS storage + build/update scratch sizes.
    unsafe {
        (rt.get_build_sizes)(
            hw.device,
            VK_AS_BUILD_TYPE_DEVICE_KHR,
            addr_of!(build_info),
            addr_of!(prim_count),
            addr_of_mut!(sizes),
        );
    }

    let (blas_buf, blas_alloc, _) = hw.create_pooled_bda_buffer(
        rt,
        sizes.acceleration_structure_size.max(256),
        VK_BUFFER_USAGE_AS_STORAGE_BIT_KHR,
        None,
    )?;
    let as_ci = VkAsCreateInfoKHR {
        s_type: STYPE_AS_CREATE_INFO_KHR,
        p_next: null(),
        create_flags: 0,
        buffer: blas_buf,
        offset: 0,
        size: sizes.acceleration_structure_size.max(256),
        ty: VK_AS_TYPE_BOTTOM_LEVEL_KHR,
        device_address: 0,
    };
    let mut blas: VkAccelerationStructureKHR = 0;
    // SAFETY: Creates persistent `BLAS` and executes GPU BVH build.
    unsafe {
        if (rt.create_as)(hw.device, addr_of!(as_ci), null(), addr_of_mut!(blas)) != VK_SUCCESS {
            return Err(RhiError::BackendInitFailed);
        }
        let (scratch_buf, scratch_mem, scratch_raw) = hw.create_bda_buffer(
            rt,
            sizes.build_scratch_size.max(256) + 256,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            None,
        )?;
        build_info.dst_as = blas;
        build_info.scratch_data = (scratch_raw + 255) & !255;
        let range = VkAsBuildRangeInfoKHR {
            primitive_count: prim_count,
            primitive_offset: 0,
            first_vertex: 0,
            transform_offset: 0,
        };
        let range_ptr: *const VkAsBuildRangeInfoKHR = addr_of!(range);

        let _ = (hw.dev_fns.reset_command_pool)(hw.device, hw.command_pool, 0);
        let begin = VkCommandBufferBeginInfo {
            s_type: STYPE_COMMAND_BUFFER_BEGIN_INFO,
            p_next: null(),
            flags: VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
            p_inheritance_info: null(),
        };
        let _ = (hw.dev_fns.begin_command_buffer)(hw.command_buffer, addr_of!(begin));
        (rt.cmd_build_as)(
            hw.command_buffer,
            1,
            addr_of!(build_info),
            addr_of!(range_ptr),
        );
        let _ = (hw.dev_fns.end_command_buffer)(hw.command_buffer);
        let submit = VkSubmitInfo {
            s_type: STYPE_SUBMIT_INFO,
            p_next: null(),
            wait_semaphore_count: 0,
            p_wait_semaphores: null(),
            p_wait_dst_stage_mask: null(),
            command_buffer_count: 1,
            p_command_buffers: addr_of!(hw.command_buffer),
            signal_semaphore_count: 0,
            p_signal_semaphores: null(),
        };
        let _ = (hw.dev_fns.queue_submit)(hw.queue, 1, addr_of!(submit), 0);
        let _ = (hw.dev_fns.queue_wait_idle)(hw.queue);
        (hw.dev_fns.destroy_buffer)(hw.device, scratch_buf, null());
        (hw.dev_fns.free_memory)(hw.device, scratch_mem, null());
    }

    let addr_info = VkAsDeviceAddressInfoKHR {
        s_type: STYPE_AS_DEVICE_ADDRESS_INFO_KHR,
        p_next: null(),
        acceleration_structure: blas,
    };
    // SAFETY: Queries GPU virtual address of built BLAS.
    let blas_addr = unsafe { (rt.get_as_addr)(hw.device, addr_of!(addr_info)) };

    let uvs: Vec<[f32; 2]> = (0..mesh.positions.len())
        .map(|i| mesh.uvs.get(i).copied().unwrap_or([0.0, 0.0]))
        .collect();

    Ok(PersistentBlasEntry {
        blas,
        blas_buf,
        blas_alloc,
        blas_addr,
        vtx_buf,
        vtx_alloc,
        vtx_addr,
        idx_buf,
        idx_alloc,
        idx_addr,
        build_scratch_size: sizes.build_scratch_size.max(256),
        update_scratch_size: sizes.update_scratch_size.max(256),
        first_vtx,
        first_tri,
        vertex_count: mesh.positions.len() as u32,
        prim_count,
        deformable,
        uvs,
    })
}
