//! Hardware DirectX Raytracing (`DXR 1.1`) `BLAS`/`TLAS` builder (`ID3D12Device5` +
//! `ID3D12GraphicsCommandList4::BuildRaytracingAccelerationStructure`) and GPU compacted-size
//! readback (`SPEC.md GPU-002`, `REN-H06`).

use std::ffi::c_void;
use std::mem::size_of;
use std::ptr::{addr_of, addr_of_mut, copy_nonoverlapping, null, null_mut};

use monorok_rhi::RhiError;

use crate::dx12_hal::imp::{
    com_release, load_dll_fn, vtbl_fn, ComObj, D3d12HeapProperties, D3d12ResourceBarrier,
    D3d12ResourceDesc, Dx12HardwareRuntime, DxgiSampleDesc, Guid, Hresult, D3D12_HEAP_TYPE_UPLOAD,
    D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_DIMENSION_BUFFER,
    D3D12_RESOURCE_STATE_GENERIC_READ, D3D12_TEXTURE_LAYOUT_ROW_MAJOR, DXGI_FORMAT_UNKNOWN,
    IID_ID3D12RESOURCE,
};
use crate::{Dx12RtSceneStats, GpuDx12RayProbe};

const DXGI_FORMAT_R32G32B32_FLOAT: u32 = 6;
const DXGI_FORMAT_R32_UINT: u32 = 42;

const D3D12_HEAP_TYPE_DEFAULT: u32 = 1;
const D3D12_HEAP_TYPE_READBACK: u32 = 3;
const D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS: u32 = 0x4;

const D3D12_RESOURCE_STATE_COMMON: u32 = 0;
const D3D12_RESOURCE_STATE_UNORDERED_ACCESS: u32 = 0x8;
const D3D12_RESOURCE_STATE_COPY_DEST: u32 = 0x0400;
const D3D12_RESOURCE_STATE_COPY_SOURCE: u32 = 0x0800;
const D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE: u32 = 0x0040_0000;

const D3D12_RESOURCE_BARRIER_TYPE_TRANSITION: u32 = 0;
const D3D12_RESOURCE_BARRIER_TYPE_UAV: u32 = 2;

const D3D12_RT_AS_TYPE_TOP_LEVEL: u32 = 0;
const D3D12_RT_AS_TYPE_BOTTOM_LEVEL: u32 = 1;
const D3D12_RT_AS_BUILD_FLAG_ALLOW_COMPACTION: u32 = 0x2;
const D3D12_RT_AS_BUILD_FLAG_PREFER_FAST_TRACE: u32 = 0x4;
const D3D12_ELEMENTS_LAYOUT_ARRAY: u32 = 0;
const D3D12_RT_GEOMETRY_TYPE_TRIANGLES: u32 = 0;
const D3D12_RT_GEOMETRY_FLAG_OPAQUE: u32 = 0x1;
const D3D12_RT_POSTBUILD_INFO_COMPACTED_SIZE: u32 = 0;

static IID_ID3D12DEVICE5: Guid = Guid {
    data1: 0x8B4F_173B,
    data2: 0x2FEA,
    data3: 0x4B80,
    data4: [0x8F, 0x58, 0x43, 0x07, 0x19, 0x1A, 0xB9, 0x5D],
};

static IID_ID3D12GRAPHICS_COMMAND_LIST4: Guid = Guid {
    data1: 0x8754_318E,
    data2: 0xD3A9,
    data3: 0x4541,
    data4: [0x98, 0xCF, 0x64, 0x5B, 0x50, 0xDC, 0x48, 0x74],
};

#[repr(C)]
#[derive(Clone, Copy)]
struct D3d12RtGeometryTrianglesDesc {
    transform_3x4: u64,
    index_format: u32,
    vertex_format: u32,
    index_count: u32,
    vertex_count: u32,
    index_buffer: u64,
    vertex_buffer_start_address: u64,
    vertex_buffer_stride_in_bytes: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct D3d12RtGeometryDesc {
    ty: u32,
    flags: u32,
    triangles: D3d12RtGeometryTrianglesDesc,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct D3d12BuildRtAsInputs {
    ty: u32,
    flags: u32,
    num_descs: u32,
    descs_layout: u32,
    descs_ptr_or_gpu_va: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct D3d12BuildRtAsDesc {
    dest_acceleration_structure_data: u64,
    inputs: D3d12BuildRtAsInputs,
    source_acceleration_structure_data: u64,
    scratch_acceleration_structure_data: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct D3d12RtPrebuildInfo {
    result_max: u64,
    build_scratch: u64,
    update_scratch: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct D3d12RtInstanceDesc {
    transform: [[f32; 4]; 3],
    instance_id_and_mask: u32,
    hit_group_and_flags: u32,
    acceleration_structure: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct D3d12RtPostbuildInfoDesc {
    dest_buffer: u64,
    info_type: u32,
    _pad: u32,
}

const _: () = {
    assert!(size_of::<D3d12RtGeometryTrianglesDesc>() == 48);
    assert!(size_of::<D3d12RtGeometryDesc>() == 56);
    assert!(size_of::<D3d12BuildRtAsInputs>() == 24);
    assert!(size_of::<D3d12BuildRtAsDesc>() == 48);
    assert!(size_of::<D3d12RtPrebuildInfo>() == 24);
    assert!(size_of::<D3d12RtInstanceDesc>() == 64);
    assert!(size_of::<D3d12RtPostbuildInfoDesc>() == 16);
};

impl Dx12HardwareRuntime {
    pub(crate) fn create_dxr_buffer(
        &self,
        heap_type: u32,
        size_bytes: u64,
        res_flags: u32,
        initial_state: u32,
        upload_bytes: Option<&[u8]>,
    ) -> Result<(*mut ComObj, u64), RhiError> {
        type CreateCommittedFn = unsafe extern "system" fn(
            *mut ComObj,
            *const D3d12HeapProperties,
            u32,
            *const D3d12ResourceDesc,
            u32,
            *const c_void,
            *const Guid,
            *mut *mut ComObj,
        ) -> Hresult;
        type MapFn =
            unsafe extern "system" fn(*mut ComObj, u32, *const c_void, *mut *mut c_void) -> Hresult;
        type UnmapFn = unsafe extern "system" fn(*mut ComObj, u32, *const c_void);
        type GetGpuVaFn = unsafe extern "system" fn(*mut ComObj) -> u64;

        let heap_props = D3d12HeapProperties {
            ty: heap_type,
            cpu_page_property: 0,
            memory_pool_preference: 0,
            creation_node_mask: 1,
            visible_node_mask: 1,
        };
        let aligned_size = (size_bytes.max(256) + 255) & !255;
        let desc = D3d12ResourceDesc {
            dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            alignment: 0,
            width: aligned_size,
            height: 1,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: DXGI_FORMAT_UNKNOWN,
            sample_desc: DxgiSampleDesc {
                count: 1,
                quality: 0,
            },
            layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            flags: res_flags,
        };
        let dev = self.device as *mut ComObj;
        let mut res: *mut ComObj = null_mut();
        // SAFETY: Allocates committed D3D12 buffer, optionally uploads host bytes, and queries GPU VA (slot 11).
        unsafe {
            let create_fn: CreateCommittedFn = vtbl_fn(dev, 27);
            if create_fn(
                dev,
                addr_of!(heap_props),
                0,
                addr_of!(desc),
                initial_state,
                null(),
                addr_of!(IID_ID3D12RESOURCE),
                addr_of_mut!(res),
            ) < 0
                || res.is_null()
            {
                return Err(RhiError::OutOfDeviceMemory);
            }
            if let Some(bytes) = upload_bytes {
                let map_fn: MapFn = vtbl_fn(res, 8);
                let unmap_fn: UnmapFn = vtbl_fn(res, 9);
                let mut mapped: *mut c_void = null_mut();
                if map_fn(res, 0, null(), addr_of_mut!(mapped)) >= 0 && !mapped.is_null() {
                    copy_nonoverlapping(bytes.as_ptr(), mapped.cast::<u8>(), bytes.len());
                    unmap_fn(res, 0, null());
                }
            }
            let get_va: GetGpuVaFn = vtbl_fn(res, 11);
            let va = get_va(res);
            Ok((res, va))
        }
    }

    #[allow(clippy::too_many_lines)]
    pub(crate) fn build_hardware_dxr_scene(
        &mut self,
        vertices_xyz: &[[f32; 3]],
        indices: &[u32],
        instances_3x4: &[[[f32; 4]; 3]],
        next_fence_value: u64,
    ) -> Result<Dx12RtSceneStats, RhiError> {
        type QiFn =
            unsafe extern "system" fn(*mut ComObj, *const Guid, *mut *mut ComObj) -> Hresult;
        type GetPrebuildFn = unsafe extern "system" fn(
            *mut ComObj,
            *const D3d12BuildRtAsInputs,
            *mut D3d12RtPrebuildInfo,
        );
        type AllocResetFn = unsafe extern "system" fn(*mut ComObj) -> Hresult;
        type ListResetFn =
            unsafe extern "system" fn(*mut ComObj, *mut ComObj, *mut ComObj) -> Hresult;
        type BarrierFn = unsafe extern "system" fn(*mut ComObj, u32, *const D3d12ResourceBarrier);
        type BuildRtAsFn = unsafe extern "system" fn(
            *mut ComObj,
            *const D3d12BuildRtAsDesc,
            u32,
            *const D3d12RtPostbuildInfoDesc,
        );
        type CopyBufFn =
            unsafe extern "system" fn(*mut ComObj, *mut ComObj, u64, *mut ComObj, u64, u64);
        type ListCloseFn = unsafe extern "system" fn(*mut ComObj) -> Hresult;
        type ExecListsFn = unsafe extern "system" fn(*mut ComObj, u32, *const *mut ComObj);
        type MapFn =
            unsafe extern "system" fn(*mut ComObj, u32, *const c_void, *mut *mut c_void) -> Hresult;
        type UnmapFn = unsafe extern "system" fn(*mut ComObj, u32, *const c_void);

        if !self.capabilities.hardware_ray_tracing {
            return Err(RhiError::BackendInitFailed);
        }
        if vertices_xyz.len() < 3
            || indices.len() < 3
            || indices.len() % 3 != 0
            || instances_3x4.is_empty()
            || indices.iter().any(|&i| (i as usize) >= vertices_xyz.len())
        {
            return Err(RhiError::InvalidDescriptorSlot);
        }

        let dev = self.device as *mut ComObj;
        let list = self.command_list as *mut ComObj;
        let alloc = self.command_allocator as *mut ComObj;
        let queue = self.command_queue as *mut ComObj;

        let mut dev5: *mut ComObj = null_mut();
        let mut list4: *mut ComObj = null_mut();
        // SAFETY: Queries `ID3D12Device5` and `ID3D12GraphicsCommandList4` COM interfaces (slot 0).
        unsafe {
            let qi_dev: QiFn = vtbl_fn(dev, 0);
            let qi_list: QiFn = vtbl_fn(list, 0);
            let _ = qi_dev(dev, addr_of!(IID_ID3D12DEVICE5), addr_of_mut!(dev5));
            let _ = qi_list(
                list,
                addr_of!(IID_ID3D12GRAPHICS_COMMAND_LIST4),
                addr_of_mut!(list4),
            );
            if dev5.is_null() || list4.is_null() {
                com_release(list4);
                com_release(dev5);
                return Err(RhiError::BackendInitFailed);
            }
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

        let mut allocated: Vec<*mut ComObj> = Vec::with_capacity(8);
        let cleanup_all = |objs: Vec<*mut ComObj>, l4: *mut ComObj, d5: *mut ComObj| {
            // SAFETY: Releases allocated D3D12 resources and queried COM interfaces.
            unsafe {
                for o in objs {
                    com_release(o);
                }
                com_release(l4);
                com_release(d5);
            }
        };

        let Ok((vtx_res, vtx_va)) = self.create_dxr_buffer(
            D3D12_HEAP_TYPE_UPLOAD,
            vtx_bytes.len() as u64,
            0,
            D3D12_RESOURCE_STATE_GENERIC_READ,
            Some(vtx_bytes),
        ) else {
            cleanup_all(allocated, list4, dev5);
            return Err(RhiError::OutOfDeviceMemory);
        };
        allocated.push(vtx_res);

        let Ok((idx_res, idx_va)) = self.create_dxr_buffer(
            D3D12_HEAP_TYPE_UPLOAD,
            idx_bytes.len() as u64,
            0,
            D3D12_RESOURCE_STATE_GENERIC_READ,
            Some(idx_bytes),
        ) else {
            cleanup_all(allocated, list4, dev5);
            return Err(RhiError::OutOfDeviceMemory);
        };
        allocated.push(idx_res);

        let blas_geom = D3d12RtGeometryDesc {
            ty: D3D12_RT_GEOMETRY_TYPE_TRIANGLES,
            flags: D3D12_RT_GEOMETRY_FLAG_OPAQUE,
            triangles: D3d12RtGeometryTrianglesDesc {
                transform_3x4: 0,
                index_format: DXGI_FORMAT_R32_UINT,
                vertex_format: DXGI_FORMAT_R32G32B32_FLOAT,
                index_count: indices.len() as u32,
                vertex_count: vertices_xyz.len() as u32,
                index_buffer: idx_va,
                vertex_buffer_start_address: vtx_va,
                vertex_buffer_stride_in_bytes: 12,
            },
        };
        let build_flags =
            D3D12_RT_AS_BUILD_FLAG_PREFER_FAST_TRACE | D3D12_RT_AS_BUILD_FLAG_ALLOW_COMPACTION;
        let blas_inputs = D3d12BuildRtAsInputs {
            ty: D3D12_RT_AS_TYPE_BOTTOM_LEVEL,
            flags: build_flags,
            num_descs: 1,
            descs_layout: D3D12_ELEMENTS_LAYOUT_ARRAY,
            descs_ptr_or_gpu_va: addr_of!(blas_geom) as usize as u64,
        };
        let mut blas_prebuild = D3d12RtPrebuildInfo::default();
        // SAFETY: Slot 63 on `ID3D12Device5` is `GetRaytracingAccelerationStructurePrebuildInfo`.
        unsafe {
            let get_prebuild: GetPrebuildFn = vtbl_fn(dev5, 63);
            get_prebuild(dev5, addr_of!(blas_inputs), addr_of_mut!(blas_prebuild));
        }

        let Ok((blas_res, blas_va)) = self.create_dxr_buffer(
            D3D12_HEAP_TYPE_DEFAULT,
            blas_prebuild.result_max,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
            None,
        ) else {
            cleanup_all(allocated, list4, dev5);
            return Err(RhiError::OutOfDeviceMemory);
        };
        allocated.push(blas_res);

        let Ok((blas_scratch_res, blas_scratch_va)) = self.create_dxr_buffer(
            D3D12_HEAP_TYPE_DEFAULT,
            blas_prebuild.build_scratch,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COMMON,
            None,
        ) else {
            cleanup_all(allocated, list4, dev5);
            return Err(RhiError::OutOfDeviceMemory);
        };
        allocated.push(blas_scratch_res);

        let mut dxr_instances = Vec::with_capacity(instances_3x4.len());
        for (i, &tr) in instances_3x4.iter().enumerate() {
            dxr_instances.push(D3d12RtInstanceDesc {
                transform: tr,
                instance_id_and_mask: ((i as u32) & 0x00FF_FFFF) | 0xFF00_0000,
                hit_group_and_flags: 0x0100_0000,
                acceleration_structure: blas_va,
            });
        }
        // SAFETY: `dxr_instances` is a contiguous `#[repr(C)]` slice of 64-byte `D3d12RtInstanceDesc` structs.
        let inst_bytes = unsafe {
            std::slice::from_raw_parts(
                dxr_instances.as_ptr().cast::<u8>(),
                dxr_instances.len() * size_of::<D3d12RtInstanceDesc>(),
            )
        };
        let Ok((inst_res, inst_va)) = self.create_dxr_buffer(
            D3D12_HEAP_TYPE_UPLOAD,
            inst_bytes.len() as u64,
            0,
            D3D12_RESOURCE_STATE_GENERIC_READ,
            Some(inst_bytes),
        ) else {
            cleanup_all(allocated, list4, dev5);
            return Err(RhiError::OutOfDeviceMemory);
        };
        allocated.push(inst_res);

        let tlas_inputs = D3d12BuildRtAsInputs {
            ty: D3D12_RT_AS_TYPE_TOP_LEVEL,
            flags: build_flags,
            num_descs: dxr_instances.len() as u32,
            descs_layout: D3D12_ELEMENTS_LAYOUT_ARRAY,
            descs_ptr_or_gpu_va: inst_va,
        };
        let mut tlas_prebuild = D3d12RtPrebuildInfo::default();
        // SAFETY: Queries TLAS prebuild sizes via `ID3D12Device5` (slot 63).
        unsafe {
            let get_prebuild: GetPrebuildFn = vtbl_fn(dev5, 63);
            get_prebuild(dev5, addr_of!(tlas_inputs), addr_of_mut!(tlas_prebuild));
        }

        let Ok((tlas_res, tlas_va)) = self.create_dxr_buffer(
            D3D12_HEAP_TYPE_DEFAULT,
            tlas_prebuild.result_max,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
            None,
        ) else {
            cleanup_all(allocated, list4, dev5);
            return Err(RhiError::OutOfDeviceMemory);
        };
        allocated.push(tlas_res);

        let Ok((tlas_scratch_res, tlas_scratch_va)) = self.create_dxr_buffer(
            D3D12_HEAP_TYPE_DEFAULT,
            tlas_prebuild.build_scratch,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COMMON,
            None,
        ) else {
            cleanup_all(allocated, list4, dev5);
            return Err(RhiError::OutOfDeviceMemory);
        };
        allocated.push(tlas_scratch_res);

        let Ok((post_uav_res, post_uav_va)) = self.create_dxr_buffer(
            D3D12_HEAP_TYPE_DEFAULT,
            256,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COMMON,
            None,
        ) else {
            cleanup_all(allocated, list4, dev5);
            return Err(RhiError::OutOfDeviceMemory);
        };
        allocated.push(post_uav_res);

        let Ok((post_rb_res, _)) = self.create_dxr_buffer(
            D3D12_HEAP_TYPE_READBACK,
            256,
            0,
            D3D12_RESOURCE_STATE_COPY_DEST,
            None,
        ) else {
            cleanup_all(allocated, list4, dev5);
            return Err(RhiError::OutOfDeviceMemory);
        };
        allocated.push(post_rb_res);

        let blas_build_desc = D3d12BuildRtAsDesc {
            dest_acceleration_structure_data: blas_va,
            inputs: blas_inputs,
            source_acceleration_structure_data: 0,
            scratch_acceleration_structure_data: blas_scratch_va,
        };
        let tlas_build_desc = D3d12BuildRtAsDesc {
            dest_acceleration_structure_data: tlas_va,
            inputs: tlas_inputs,
            source_acceleration_structure_data: 0,
            scratch_acceleration_structure_data: tlas_scratch_va,
        };
        let blas_post_desc = D3d12RtPostbuildInfoDesc {
            dest_buffer: post_uav_va,
            info_type: D3D12_RT_POSTBUILD_INFO_COMPACTED_SIZE,
            _pad: 0,
        };
        let tlas_post_desc = D3d12RtPostbuildInfoDesc {
            dest_buffer: post_uav_va + 8,
            info_type: D3D12_RT_POSTBUILD_INFO_COMPACTED_SIZE,
            _pad: 0,
        };

        // SAFETY: Records DXR 1.1 `BuildRaytracingAccelerationStructure` (slot 72) for BLAS + TLAS,
        // synchronizes via UAV barrier, copies postbuild compacted sizes to readback, and waits on fence.
        let wait_res = unsafe {
            let ar: AllocResetFn = vtbl_fn(alloc, 8);
            let _ = ar(alloc);
            let lr: ListResetFn = vtbl_fn(list4, 10);
            let _ = lr(list4, alloc, null_mut());

            let barrier_fn: BarrierFn = vtbl_fn(list4, 26);
            let build_as: BuildRtAsFn = vtbl_fn(list4, 72);
            let copy_buf: CopyBufFn = vtbl_fn(list4, 15);

            let init_barriers = [
                D3d12ResourceBarrier {
                    ty: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                    flags: 0,
                    p_resource: blas_scratch_res,
                    subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    state_before: D3D12_RESOURCE_STATE_COMMON,
                    state_after: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    _pad: 0,
                },
                D3d12ResourceBarrier {
                    ty: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                    flags: 0,
                    p_resource: tlas_scratch_res,
                    subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    state_before: D3D12_RESOURCE_STATE_COMMON,
                    state_after: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    _pad: 0,
                },
                D3d12ResourceBarrier {
                    ty: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                    flags: 0,
                    p_resource: post_uav_res,
                    subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    state_before: D3D12_RESOURCE_STATE_COMMON,
                    state_after: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    _pad: 0,
                },
            ];
            barrier_fn(list4, init_barriers.len() as u32, init_barriers.as_ptr());

            build_as(
                list4,
                addr_of!(blas_build_desc),
                1,
                addr_of!(blas_post_desc),
            );
            let blas_uav_barrier = D3d12ResourceBarrier {
                ty: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                flags: 0,
                p_resource: blas_res,
                subresource: 0,
                state_before: 0,
                state_after: 0,
                _pad: 0,
            };
            barrier_fn(list4, 1, addr_of!(blas_uav_barrier));

            build_as(
                list4,
                addr_of!(tlas_build_desc),
                1,
                addr_of!(tlas_post_desc),
            );
            let post_barriers = [
                D3d12ResourceBarrier {
                    ty: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                    flags: 0,
                    p_resource: tlas_res,
                    subresource: 0,
                    state_before: 0,
                    state_after: 0,
                    _pad: 0,
                },
                D3d12ResourceBarrier {
                    ty: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                    flags: 0,
                    p_resource: post_uav_res,
                    subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    state_before: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    state_after: D3D12_RESOURCE_STATE_COPY_SOURCE,
                    _pad: 0,
                },
            ];
            barrier_fn(list4, post_barriers.len() as u32, post_barriers.as_ptr());

            copy_buf(list4, post_rb_res, 0, post_uav_res, 0, 16);

            let lc: ListCloseFn = vtbl_fn(list4, 9);
            let _ = lc(list4);
            let exec: ExecListsFn = vtbl_fn(queue, 10);
            let list_base = self.command_list as *mut ComObj;
            exec(queue, 1, addr_of!(list_base));

            self.wait_for_gpu_idle(next_fence_value)
        };

        let mut compacted = [0u64; 2];
        if wait_res.is_ok() {
            // SAFETY: Maps `post_rb_res` after GPU fence completion to read `[blas_compacted, tlas_compacted]`.
            unsafe {
                let map_fn: MapFn = vtbl_fn(post_rb_res, 8);
                let unmap_fn: UnmapFn = vtbl_fn(post_rb_res, 9);
                let mut mapped: *mut c_void = null_mut();
                if map_fn(post_rb_res, 0, null(), addr_of_mut!(mapped)) >= 0 && !mapped.is_null() {
                    compacted = std::ptr::read_unaligned(mapped.cast::<[u64; 2]>());
                    unmap_fn(post_rb_res, 0, null());
                }
            }
        }

        cleanup_all(allocated, list4, dev5);
        wait_res?;

        Ok(Dx12RtSceneStats {
            blas_gpu_va: blas_va,
            tlas_gpu_va: tlas_va,
            blas_prebuild_bytes: blas_prebuild.result_max,
            tlas_prebuild_bytes: tlas_prebuild.result_max,
            blas_compacted_bytes: compacted[0],
            tlas_compacted_bytes: compacted[1],
        })
    }

    #[allow(clippy::too_many_lines)]
    pub(crate) fn execute_hardware_dxr_ray_query_pass(
        &mut self,
        dxil_bytes: &[u8],
        vertices_xyz: &[[f32; 3]],
        indices: &[u32],
        probes: &[GpuDx12RayProbe],
        next_fence_value: u64,
    ) -> Result<Vec<u32>, RhiError> {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct D3d12RootDescriptorTable {
            num_ranges: u32,
            p_ranges: *const c_void,
        }

        #[repr(C)]
        #[derive(Clone, Copy)]
        struct D3d12RootDescriptor {
            shader_register: u32,
            register_space: u32,
        }

        #[repr(C)]
        #[derive(Clone, Copy)]
        union D3d12RootParamUnion {
            table: D3d12RootDescriptorTable,
            descriptor: D3d12RootDescriptor,
        }

        #[repr(C)]
        #[derive(Clone, Copy)]
        struct D3d12RootParameter {
            parameter_type: u32,
            u: D3d12RootParamUnion,
            shader_visibility: u32,
        }

        #[repr(C)]
        struct D3d12RootSignatureDesc {
            num_parameters: u32,
            p_parameters: *const D3d12RootParameter,
            num_static_samplers: u32,
            p_static_samplers: *const c_void,
            flags: u32,
        }

        #[repr(C)]
        struct D3d12ComputePipelineStateDesc {
            p_root_signature: *mut ComObj,
            cs_bytecode: *const c_void,
            cs_bytecode_length: usize,
            node_mask: u32,
            cached_pso: *const c_void,
            cached_pso_length: usize,
            flags: u32,
        }

        const _: () = assert!(size_of::<D3d12RootParameter>() == 32);
        const _: () = assert!(size_of::<D3d12ComputePipelineStateDesc>() == 56);

        static IID_ID3D12ROOTSIGNATURE: Guid = Guid {
            data1: 0xC54A_6B66,
            data2: 0x72DF,
            data3: 0x4EE8,
            data4: [0x8B, 0xE5, 0xA9, 0x46, 0xA1, 0x42, 0x92, 0x14],
        };
        static IID_ID3D12PIPELINESTATE: Guid = Guid {
            data1: 0x765A_30F3,
            data2: 0xF624,
            data3: 0x4C6F,
            data4: [0xA8, 0x28, 0xAC, 0xE9, 0x48, 0x62, 0x24, 0x45],
        };

        type SerializeRsFn = unsafe extern "system" fn(
            *const D3d12RootSignatureDesc,
            u32,
            *mut *mut ComObj,
            *mut *mut ComObj,
        ) -> Hresult;
        type BlobGetPtrFn = unsafe extern "system" fn(*mut ComObj) -> *const c_void;
        type BlobGetSizeFn = unsafe extern "system" fn(*mut ComObj) -> usize;
        type CreateRsFn = unsafe extern "system" fn(
            *mut ComObj,
            u32,
            *const c_void,
            usize,
            *const Guid,
            *mut *mut ComObj,
        ) -> Hresult;
        type CreateComputePsoFn = unsafe extern "system" fn(
            *mut ComObj,
            *const D3d12ComputePipelineStateDesc,
            *const Guid,
            *mut *mut ComObj,
        ) -> Hresult;
        type QiFn =
            unsafe extern "system" fn(*mut ComObj, *const Guid, *mut *mut ComObj) -> Hresult;
        type GetPrebuildFn = unsafe extern "system" fn(
            *mut ComObj,
            *const D3d12BuildRtAsInputs,
            *mut D3d12RtPrebuildInfo,
        );
        type AllocResetFn = unsafe extern "system" fn(*mut ComObj) -> Hresult;
        type ListResetFn =
            unsafe extern "system" fn(*mut ComObj, *mut ComObj, *mut ComObj) -> Hresult;
        type BarrierFn = unsafe extern "system" fn(*mut ComObj, u32, *const D3d12ResourceBarrier);
        type BuildRtAsFn = unsafe extern "system" fn(
            *mut ComObj,
            *const D3d12BuildRtAsDesc,
            u32,
            *const D3d12RtPostbuildInfoDesc,
        );
        type SetPsoFn = unsafe extern "system" fn(*mut ComObj, *mut ComObj);
        type SetRootSigFn = unsafe extern "system" fn(*mut ComObj, *mut ComObj);
        type SetRootGpuVaFn = unsafe extern "system" fn(*mut ComObj, u32, u64);
        type DispatchFn = unsafe extern "system" fn(*mut ComObj, u32, u32, u32);
        type CopyBufFn =
            unsafe extern "system" fn(*mut ComObj, *mut ComObj, u64, *mut ComObj, u64, u64);
        type ListCloseFn = unsafe extern "system" fn(*mut ComObj) -> Hresult;
        type ExecListsFn = unsafe extern "system" fn(*mut ComObj, u32, *const *mut ComObj);
        type MapFn =
            unsafe extern "system" fn(*mut ComObj, u32, *const c_void, *mut *mut c_void) -> Hresult;
        type UnmapFn = unsafe extern "system" fn(*mut ComObj, u32, *const c_void);

        if !self.capabilities.hardware_ray_tracing
            || dxil_bytes.is_empty()
            || vertices_xyz.len() < 3
            || indices.len() < 3
            || probes.is_empty()
        {
            return Err(RhiError::InvalidDescriptorSlot);
        }

        let dev = self.device as *mut ComObj;
        let list = self.command_list as *mut ComObj;
        let alloc = self.command_allocator as *mut ComObj;
        let queue = self.command_queue as *mut ComObj;

        // 1. Serialize 4-parameter Root Signature (`CBV b0`, `SRV t0`, `SRV t1`, `UAV u0`) & compile Compute PSO!
        let params = [
            D3d12RootParameter {
                parameter_type: 2, // D3D12_ROOT_PARAMETER_TYPE_CBV
                u: D3d12RootParamUnion {
                    descriptor: D3d12RootDescriptor {
                        shader_register: 0,
                        register_space: 0,
                    },
                },
                shader_visibility: 0,
            },
            D3d12RootParameter {
                parameter_type: 3, // D3D12_ROOT_PARAMETER_TYPE_SRV (t0 = TLAS)
                u: D3d12RootParamUnion {
                    descriptor: D3d12RootDescriptor {
                        shader_register: 0,
                        register_space: 0,
                    },
                },
                shader_visibility: 0,
            },
            D3d12RootParameter {
                parameter_type: 3, // D3D12_ROOT_PARAMETER_TYPE_SRV (t1 = Probes)
                u: D3d12RootParamUnion {
                    descriptor: D3d12RootDescriptor {
                        shader_register: 1,
                        register_space: 0,
                    },
                },
                shader_visibility: 0,
            },
            D3d12RootParameter {
                parameter_type: 4, // D3D12_ROOT_PARAMETER_TYPE_UAV (u0 = VisibilityOut)
                u: D3d12RootParamUnion {
                    descriptor: D3d12RootDescriptor {
                        shader_register: 0,
                        register_space: 0,
                    },
                },
                shader_visibility: 0,
            },
        ];
        let rs_desc = D3d12RootSignatureDesc {
            num_parameters: params.len() as u32,
            p_parameters: params.as_ptr(),
            num_static_samplers: 0,
            p_static_samplers: null(),
            flags: 0,
        };

        let mut root_sig: *mut ComObj = null_mut();
        let mut pso: *mut ComObj = null_mut();
        let mut dev5: *mut ComObj = null_mut();
        let mut list4: *mut ComObj = null_mut();

        // SAFETY: Serializes root signature via `D3D12SerializeRootSignature`, creates `ID3D12RootSignature`
        // (slot 16) + `ID3D12PipelineState` (slot 11), and queries `ID3D12Device5` / `ID3D12GraphicsCommandList4`.
        unsafe {
            let Some(ser_fn) =
                load_dll_fn::<SerializeRsFn>(self.d3d12_mod, c"D3D12SerializeRootSignature")
            else {
                return Err(RhiError::BackendInitFailed);
            };
            let mut sig_blob: *mut ComObj = null_mut();
            let mut err_blob: *mut ComObj = null_mut();
            if ser_fn(
                addr_of!(rs_desc),
                1,
                addr_of_mut!(sig_blob),
                addr_of_mut!(err_blob),
            ) < 0
                || sig_blob.is_null()
            {
                com_release(err_blob);
                com_release(sig_blob);
                return Err(RhiError::BackendInitFailed);
            }
            com_release(err_blob);

            let get_ptr: BlobGetPtrFn = vtbl_fn(sig_blob, 3);
            let get_sz: BlobGetSizeFn = vtbl_fn(sig_blob, 4);
            let create_rs: CreateRsFn = vtbl_fn(dev, 16);
            let rs_hr = create_rs(
                dev,
                0,
                get_ptr(sig_blob),
                get_sz(sig_blob),
                addr_of!(IID_ID3D12ROOTSIGNATURE),
                addr_of_mut!(root_sig),
            );
            com_release(sig_blob);
            if rs_hr < 0 || root_sig.is_null() {
                return Err(RhiError::BackendInitFailed);
            }

            let pso_desc = D3d12ComputePipelineStateDesc {
                p_root_signature: root_sig,
                cs_bytecode: dxil_bytes.as_ptr().cast::<c_void>(),
                cs_bytecode_length: dxil_bytes.len(),
                node_mask: 0,
                cached_pso: null(),
                cached_pso_length: 0,
                flags: 0,
            };
            let create_pso: CreateComputePsoFn = vtbl_fn(dev, 11);
            if create_pso(
                dev,
                addr_of!(pso_desc),
                addr_of!(IID_ID3D12PIPELINESTATE),
                addr_of_mut!(pso),
            ) < 0
                || pso.is_null()
            {
                com_release(root_sig);
                return Err(RhiError::BackendInitFailed);
            }

            let qi_dev: QiFn = vtbl_fn(dev, 0);
            let qi_list: QiFn = vtbl_fn(list, 0);
            let _ = qi_dev(dev, addr_of!(IID_ID3D12DEVICE5), addr_of_mut!(dev5));
            let _ = qi_list(
                list,
                addr_of!(IID_ID3D12GRAPHICS_COMMAND_LIST4),
                addr_of_mut!(list4),
            );
            if dev5.is_null() || list4.is_null() {
                com_release(list4);
                com_release(dev5);
                com_release(pso);
                com_release(root_sig);
                return Err(RhiError::BackendInitFailed);
            }
        }

        let probe_count = probes.len() as u32;
        let cbv_data = [probe_count, 0u32, 0u32, 0u32];
        // SAFETY: Contiguous `#[repr(C)]` POD buffers.
        let (vtx_bytes, idx_bytes, probe_bytes, cbv_bytes) = unsafe {
            (
                std::slice::from_raw_parts(
                    vertices_xyz.as_ptr().cast::<u8>(),
                    std::mem::size_of_val(vertices_xyz),
                ),
                std::slice::from_raw_parts(
                    indices.as_ptr().cast::<u8>(),
                    std::mem::size_of_val(indices),
                ),
                std::slice::from_raw_parts(
                    probes.as_ptr().cast::<u8>(),
                    std::mem::size_of_val(probes),
                ),
                std::slice::from_raw_parts(cbv_data.as_ptr().cast::<u8>(), 16),
            )
        };

        let mut objs = vec![pso, root_sig, list4, dev5];
        let release_objs = |items: Vec<*mut ComObj>| {
            // SAFETY: Releases COM handles.
            unsafe {
                for item in items {
                    com_release(item);
                }
            }
        };

        let Ok((vtx_res, vtx_va)) = self.create_dxr_buffer(
            D3D12_HEAP_TYPE_UPLOAD,
            vtx_bytes.len() as u64,
            0,
            D3D12_RESOURCE_STATE_GENERIC_READ,
            Some(vtx_bytes),
        ) else {
            release_objs(objs);
            return Err(RhiError::OutOfDeviceMemory);
        };
        objs.push(vtx_res);

        let Ok((idx_res, idx_va)) = self.create_dxr_buffer(
            D3D12_HEAP_TYPE_UPLOAD,
            idx_bytes.len() as u64,
            0,
            D3D12_RESOURCE_STATE_GENERIC_READ,
            Some(idx_bytes),
        ) else {
            release_objs(objs);
            return Err(RhiError::OutOfDeviceMemory);
        };
        objs.push(idx_res);

        let blas_geom = D3d12RtGeometryDesc {
            ty: D3D12_RT_GEOMETRY_TYPE_TRIANGLES,
            flags: D3D12_RT_GEOMETRY_FLAG_OPAQUE,
            triangles: D3d12RtGeometryTrianglesDesc {
                transform_3x4: 0,
                index_format: DXGI_FORMAT_R32_UINT,
                vertex_format: DXGI_FORMAT_R32G32B32_FLOAT,
                index_count: indices.len() as u32,
                vertex_count: vertices_xyz.len() as u32,
                index_buffer: idx_va,
                vertex_buffer_start_address: vtx_va,
                vertex_buffer_stride_in_bytes: 12,
            },
        };
        let blas_inputs = D3d12BuildRtAsInputs {
            ty: D3D12_RT_AS_TYPE_BOTTOM_LEVEL,
            flags: D3D12_RT_AS_BUILD_FLAG_PREFER_FAST_TRACE,
            num_descs: 1,
            descs_layout: D3D12_ELEMENTS_LAYOUT_ARRAY,
            descs_ptr_or_gpu_va: addr_of!(blas_geom) as usize as u64,
        };
        let mut blas_prebuild = D3d12RtPrebuildInfo::default();
        // SAFETY: Queries BLAS prebuild sizes.
        unsafe {
            let get_pb: GetPrebuildFn = vtbl_fn(dev5, 63);
            get_pb(dev5, addr_of!(blas_inputs), addr_of_mut!(blas_prebuild));
        }

        let Ok((blas_res, blas_va)) = self.create_dxr_buffer(
            D3D12_HEAP_TYPE_DEFAULT,
            blas_prebuild.result_max,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
            None,
        ) else {
            release_objs(objs);
            return Err(RhiError::OutOfDeviceMemory);
        };
        objs.push(blas_res);

        let Ok((blas_scratch, blas_scratch_va)) = self.create_dxr_buffer(
            D3D12_HEAP_TYPE_DEFAULT,
            blas_prebuild.build_scratch,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COMMON,
            None,
        ) else {
            release_objs(objs);
            return Err(RhiError::OutOfDeviceMemory);
        };
        objs.push(blas_scratch);

        let inst_desc = D3d12RtInstanceDesc {
            transform: [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
            ],
            instance_id_and_mask: 0xFF00_0000,
            hit_group_and_flags: 0x0100_0000,
            acceleration_structure: blas_va,
        };
        // SAFETY: 64-byte POD `D3d12RtInstanceDesc`.
        let inst_bytes =
            unsafe { std::slice::from_raw_parts(addr_of!(inst_desc).cast::<u8>(), 64) };
        let Ok((inst_res, inst_va)) = self.create_dxr_buffer(
            D3D12_HEAP_TYPE_UPLOAD,
            64,
            0,
            D3D12_RESOURCE_STATE_GENERIC_READ,
            Some(inst_bytes),
        ) else {
            release_objs(objs);
            return Err(RhiError::OutOfDeviceMemory);
        };
        objs.push(inst_res);

        let tlas_inputs = D3d12BuildRtAsInputs {
            ty: D3D12_RT_AS_TYPE_TOP_LEVEL,
            flags: D3D12_RT_AS_BUILD_FLAG_PREFER_FAST_TRACE,
            num_descs: 1,
            descs_layout: D3D12_ELEMENTS_LAYOUT_ARRAY,
            descs_ptr_or_gpu_va: inst_va,
        };
        let mut tlas_prebuild = D3d12RtPrebuildInfo::default();
        // SAFETY: Queries TLAS prebuild sizes.
        unsafe {
            let get_pb: GetPrebuildFn = vtbl_fn(dev5, 63);
            get_pb(dev5, addr_of!(tlas_inputs), addr_of_mut!(tlas_prebuild));
        }

        let Ok((tlas_res, tlas_va)) = self.create_dxr_buffer(
            D3D12_HEAP_TYPE_DEFAULT,
            tlas_prebuild.result_max,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
            None,
        ) else {
            release_objs(objs);
            return Err(RhiError::OutOfDeviceMemory);
        };
        objs.push(tlas_res);

        let Ok((tlas_scratch, tlas_scratch_va)) = self.create_dxr_buffer(
            D3D12_HEAP_TYPE_DEFAULT,
            tlas_prebuild.build_scratch,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COMMON,
            None,
        ) else {
            release_objs(objs);
            return Err(RhiError::OutOfDeviceMemory);
        };
        objs.push(tlas_scratch);

        let Ok((cbv_res, cbv_va)) = self.create_dxr_buffer(
            D3D12_HEAP_TYPE_UPLOAD,
            256,
            0,
            D3D12_RESOURCE_STATE_GENERIC_READ,
            Some(cbv_bytes),
        ) else {
            release_objs(objs);
            return Err(RhiError::OutOfDeviceMemory);
        };
        objs.push(cbv_res);

        let Ok((probes_res, probes_va)) = self.create_dxr_buffer(
            D3D12_HEAP_TYPE_UPLOAD,
            probe_bytes.len() as u64,
            0,
            D3D12_RESOURCE_STATE_GENERIC_READ,
            Some(probe_bytes),
        ) else {
            release_objs(objs);
            return Err(RhiError::OutOfDeviceMemory);
        };
        objs.push(probes_res);

        let out_bytes_len = u64::from(probe_count) * 4;
        let Ok((out_uav_res, out_uav_va)) = self.create_dxr_buffer(
            D3D12_HEAP_TYPE_DEFAULT,
            out_bytes_len,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COMMON,
            None,
        ) else {
            release_objs(objs);
            return Err(RhiError::OutOfDeviceMemory);
        };
        objs.push(out_uav_res);

        let Ok((out_rb_res, _)) = self.create_dxr_buffer(
            D3D12_HEAP_TYPE_READBACK,
            out_bytes_len,
            0,
            D3D12_RESOURCE_STATE_COPY_DEST,
            None,
        ) else {
            release_objs(objs);
            return Err(RhiError::OutOfDeviceMemory);
        };
        objs.push(out_rb_res);

        let blas_build = D3d12BuildRtAsDesc {
            dest_acceleration_structure_data: blas_va,
            inputs: blas_inputs,
            source_acceleration_structure_data: 0,
            scratch_acceleration_structure_data: blas_scratch_va,
        };
        let tlas_build = D3d12BuildRtAsDesc {
            dest_acceleration_structure_data: tlas_va,
            inputs: tlas_inputs,
            source_acceleration_structure_data: 0,
            scratch_acceleration_structure_data: tlas_scratch_va,
        };

        // SAFETY: Records BLAS + TLAS builds, binds DX12 Compute PSO + Root Signature + Root GPU VAs,
        // dispatches DXR 1.1 `TraceRayInline` compute threads, copies UAV -> Readback, and waits on fence.
        let wait_res = unsafe {
            let ar: AllocResetFn = vtbl_fn(alloc, 8);
            let _ = ar(alloc);
            let lr: ListResetFn = vtbl_fn(list4, 10);
            let _ = lr(list4, alloc, pso);

            let barrier_fn: BarrierFn = vtbl_fn(list4, 26);
            let build_as: BuildRtAsFn = vtbl_fn(list4, 72);
            let set_pso: SetPsoFn = vtbl_fn(list4, 25);
            let set_rs: SetRootSigFn = vtbl_fn(list4, 29);
            let set_cbv: SetRootGpuVaFn = vtbl_fn(list4, 37);
            let set_srv: SetRootGpuVaFn = vtbl_fn(list4, 39);
            let set_uav: SetRootGpuVaFn = vtbl_fn(list4, 41);
            let dispatch: DispatchFn = vtbl_fn(list4, 14);
            let copy_buf: CopyBufFn = vtbl_fn(list4, 15);

            let init_barriers = [
                D3d12ResourceBarrier {
                    ty: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                    flags: 0,
                    p_resource: blas_scratch,
                    subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    state_before: D3D12_RESOURCE_STATE_COMMON,
                    state_after: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    _pad: 0,
                },
                D3d12ResourceBarrier {
                    ty: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                    flags: 0,
                    p_resource: tlas_scratch,
                    subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    state_before: D3D12_RESOURCE_STATE_COMMON,
                    state_after: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    _pad: 0,
                },
                D3d12ResourceBarrier {
                    ty: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                    flags: 0,
                    p_resource: out_uav_res,
                    subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    state_before: D3D12_RESOURCE_STATE_COMMON,
                    state_after: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    _pad: 0,
                },
            ];
            barrier_fn(list4, init_barriers.len() as u32, init_barriers.as_ptr());

            build_as(list4, addr_of!(blas_build), 0, null());
            let blas_uav = D3d12ResourceBarrier {
                ty: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                flags: 0,
                p_resource: blas_res,
                subresource: 0,
                state_before: 0,
                state_after: 0,
                _pad: 0,
            };
            barrier_fn(list4, 1, addr_of!(blas_uav));

            build_as(list4, addr_of!(tlas_build), 0, null());
            let tlas_uav = D3d12ResourceBarrier {
                ty: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                flags: 0,
                p_resource: tlas_res,
                subresource: 0,
                state_before: 0,
                state_after: 0,
                _pad: 0,
            };
            barrier_fn(list4, 1, addr_of!(tlas_uav));

            set_pso(list4, pso);
            set_rs(list4, root_sig);
            set_cbv(list4, 0, cbv_va);
            set_srv(list4, 1, tlas_va);
            set_srv(list4, 2, probes_va);
            set_uav(list4, 3, out_uav_va);
            dispatch(list4, probe_count.div_ceil(64), 1, 1);

            let to_copy = D3d12ResourceBarrier {
                ty: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                flags: 0,
                p_resource: out_uav_res,
                subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                state_before: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                state_after: D3D12_RESOURCE_STATE_COPY_SOURCE,
                _pad: 0,
            };
            barrier_fn(list4, 1, addr_of!(to_copy));
            copy_buf(list4, out_rb_res, 0, out_uav_res, 0, out_bytes_len);

            let lc: ListCloseFn = vtbl_fn(list4, 9);
            let _ = lc(list4);
            let exec: ExecListsFn = vtbl_fn(queue, 10);
            let list_base = self.command_list as *mut ComObj;
            exec(queue, 1, addr_of!(list_base));

            self.wait_for_gpu_idle(next_fence_value)
        };

        let mut results = vec![0xFFFF_FFFFu32; probe_count as usize];
        if wait_res.is_ok() {
            // SAFETY: Maps `out_rb_res` after GPU fence completion and copies `probe_count` words.
            unsafe {
                let map_fn: MapFn = vtbl_fn(out_rb_res, 8);
                let unmap_fn: UnmapFn = vtbl_fn(out_rb_res, 9);
                let mut mapped: *mut c_void = null_mut();
                if map_fn(out_rb_res, 0, null(), addr_of_mut!(mapped)) >= 0 && !mapped.is_null() {
                    copy_nonoverlapping(
                        mapped.cast::<u32>(),
                        results.as_mut_ptr(),
                        probe_count as usize,
                    );
                    unmap_fn(out_rb_res, 0, null());
                }
            }
        }

        release_objs(objs);
        wait_res?;
        Ok(results)
    }
}
