//! Private DirectX 12 / DXR 1.1 constants, COM vtable signatures, `#[repr(C)]` ABI structs,
//! ring-buffer upload bump allocator, and pure CPU math/packing helpers for [`super::Dx12Renderer`].

use std::ffi::c_void;
use std::ptr::copy_nonoverlapping;

use monorok_rhi::RhiError;

use crate::dx12_hal::imp::{
    ComObj, D3d12HeapProperties, D3d12ResourceBarrier, D3d12ResourceDesc, D3d12TextureCopyLocation,
    Guid, Hresult, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
};

pub(super) type DeformBatchEntry = (usize, Vec<[f32; 3]>, Vec<Dx12PackedVertex>);

pub(super) const DX12_FRAMES_IN_FLIGHT: usize = 2;
pub(super) const MAX_DX12_INSTANCES: usize = 8_192;
pub(super) const DX12_PBR_GRID_DIM: u32 = 16;
pub(super) const DX12_UI_GRID_DIM: u32 = 4;
pub(super) const DXGI_FORMAT_R32G32B32_FLOAT: u32 = 6;
pub(super) const DXGI_FORMAT_R32_UINT: u32 = 42;
pub(super) const DXGI_FORMAT_BC7_UNORM: u32 = 98;
pub(super) const D3D12_HEAP_TYPE_DEFAULT: u32 = 1;
pub(super) const D3D12_HEAP_TYPE_READBACK: u32 = 3;
pub(super) const D3D12_RESOURCE_DIMENSION_TEXTURE2D: u32 = 3;
pub(super) const D3D12_TEXTURE_LAYOUT_UNKNOWN: u32 = 0;
pub(super) const D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS: u32 = 0x4;
pub(super) const D3D12_RESOURCE_STATE_COMMON: u32 = 0;
pub(super) const D3D12_RESOURCE_STATE_UNORDERED_ACCESS: u32 = 0x8;
pub(super) const D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE: u32 = 0x40;
pub(super) const D3D12_RESOURCE_STATE_COPY_SOURCE: u32 = 0x0800;
pub(super) const D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE: u32 = 0x0040_0000;
pub(super) const D3D12_RESOURCE_BARRIER_TYPE_TRANSITION: u32 = 0;
pub(super) const D3D12_RESOURCE_BARRIER_TYPE_UAV: u32 = 2;
pub(super) const D3D12_QUERY_HEAP_TYPE_TIMESTAMP: u32 = 1;
pub(super) const D3D12_QUERY_TYPE_TIMESTAMP: u32 = 2;
pub(super) const DX12_PASS_TIMESTAMP_COUNT: u32 = 5;
pub(super) const D3D12_RT_AS_TYPE_TOP_LEVEL: u32 = 0;
pub(super) const D3D12_RT_AS_TYPE_BOTTOM_LEVEL: u32 = 1;
pub(super) const D3D12_RT_AS_BUILD_FLAG_ALLOW_UPDATE: u32 = 0x1;
pub(super) const D3D12_RT_AS_BUILD_FLAG_PERFORM_UPDATE: u32 = 0x2;
pub(super) const D3D12_RT_AS_BUILD_FLAG_PREFER_FAST_TRACE: u32 = 0x4;
pub(super) const D3D12_TEXTURE_DATA_PITCH_ALIGNMENT: u32 = 256;

#[must_use]
pub(crate) const fn align_d3d12_row_pitch(width: u32) -> u32 {
    let raw = width.saturating_mul(4);
    (raw.saturating_add(D3D12_TEXTURE_DATA_PITCH_ALIGNMENT - 1))
        & !(D3D12_TEXTURE_DATA_PITCH_ALIGNMENT - 1)
}
pub(super) const D3D12_ELEMENTS_LAYOUT_ARRAY: u32 = 0;
pub(super) const D3D12_RT_GEOMETRY_TYPE_TRIANGLES: u32 = 0;
pub(super) const D3D12_RT_GEOMETRY_FLAG_OPAQUE: u32 = 0x1;

pub(super) static IID_ID3D12DEVICE5: Guid = Guid {
    data1: 0x8B4F_173B,
    data2: 0x2FEA,
    data3: 0x4B80,
    data4: [0x8F, 0x58, 0x43, 0x07, 0x19, 0x1A, 0xB9, 0x5D],
};
pub(super) static IID_ID3D12GRAPHICS_COMMAND_LIST4: Guid = Guid {
    data1: 0x8754_318E,
    data2: 0xD3A9,
    data3: 0x4541,
    data4: [0x98, 0xCF, 0x64, 0x5B, 0x50, 0xDC, 0x48, 0x74],
};
pub(super) static IID_ID3D12ROOTSIGNATURE: Guid = Guid {
    data1: 0xC54A_6B66,
    data2: 0x72DF,
    data3: 0x4EE8,
    data4: [0x8B, 0xE5, 0xA9, 0x46, 0xA1, 0x42, 0x92, 0x14],
};
pub(super) static IID_ID3D12PIPELINESTATE: Guid = Guid {
    data1: 0x765A_30F3,
    data2: 0xF624,
    data3: 0x4C6F,
    data4: [0xA8, 0x28, 0xAC, 0xE9, 0x48, 0x62, 0x24, 0x45],
};
pub(super) static IID_ID3D12QUERYHEAP: Guid = Guid {
    data1: 0x0D96_58AE,
    data2: 0xED45,
    data3: 0x469E,
    data4: [0xA6, 0x1D, 0x97, 0x0E, 0xC5, 0x83, 0xCA, 0xB4],
};

pub(super) type SerializeRsFn = unsafe extern "system" fn(
    *const RootSignatureDesc,
    u32,
    *mut *mut ComObj,
    *mut *mut ComObj,
) -> Hresult;
pub(super) type BlobGetPtrFn = unsafe extern "system" fn(*mut ComObj) -> *const c_void;
pub(super) type BlobGetSizeFn = unsafe extern "system" fn(*mut ComObj) -> usize;
pub(super) type CreateRsFn = unsafe extern "system" fn(
    *mut ComObj,
    u32,
    *const c_void,
    usize,
    *const Guid,
    *mut *mut ComObj,
) -> Hresult;
pub(super) type CreatePsoFn = unsafe extern "system" fn(
    *mut ComObj,
    *const ComputePsoDesc,
    *const Guid,
    *mut *mut ComObj,
) -> Hresult;
pub(super) type CreateAllocFn =
    unsafe extern "system" fn(*mut ComObj, u32, *const Guid, *mut *mut ComObj) -> Hresult;
pub(super) type CreateCommittedFn = unsafe extern "system" fn(
    *mut ComObj,
    *const D3d12HeapProperties,
    u32,
    *const D3d12ResourceDesc,
    u32,
    *const c_void,
    *const Guid,
    *mut *mut ComObj,
) -> Hresult;
pub(super) type CreateQueryHeapFn = unsafe extern "system" fn(
    *mut ComObj,
    *const D3d12QueryHeapDesc,
    *const Guid,
    *mut *mut ComObj,
) -> Hresult;
pub(super) type ComQiFn =
    unsafe extern "system" fn(*mut ComObj, *const Guid, *mut *mut ComObj) -> Hresult;
pub(super) type GetPrebuildFn =
    unsafe extern "system" fn(*mut ComObj, *const BuildRtAsInputs, *mut RtPrebuildInfo);
pub(super) type GetTsFreqFn = unsafe extern "system" fn(*mut ComObj, *mut u64) -> Hresult;
pub(super) type GetBackIdxFn = unsafe extern "system" fn(*mut ComObj) -> u32;
pub(super) type GetBufferFn =
    unsafe extern "system" fn(*mut ComObj, u32, *const Guid, *mut *mut ComObj) -> Hresult;
pub(super) type AllocResetFn = unsafe extern "system" fn(*mut ComObj) -> Hresult;
pub(super) type ListResetFn =
    unsafe extern "system" fn(*mut ComObj, *mut ComObj, *mut ComObj) -> Hresult;
pub(super) type BarrierFn =
    unsafe extern "system" fn(*mut ComObj, u32, *const D3d12ResourceBarrier);
pub(super) type BuildRtAsFn =
    unsafe extern "system" fn(*mut ComObj, *const BuildRtAsDesc, u32, *const c_void);
pub(super) type SetPsoFn = unsafe extern "system" fn(*mut ComObj, *mut ComObj);
pub(super) type SetRootSigFn = unsafe extern "system" fn(*mut ComObj, *mut ComObj);
pub(super) type SetRootGpuVaFn = unsafe extern "system" fn(*mut ComObj, u32, u64);
pub(super) type DispatchFn = unsafe extern "system" fn(*mut ComObj, u32, u32, u32);
pub(super) type CopyBufFn =
    unsafe extern "system" fn(*mut ComObj, *mut ComObj, u64, *mut ComObj, u64, u64);
pub(super) type EndQueryFn = unsafe extern "system" fn(*mut ComObj, *mut ComObj, u32, u32);
pub(super) type ResolveQueryFn =
    unsafe extern "system" fn(*mut ComObj, *mut ComObj, u32, u32, u32, *mut ComObj, u64);
pub(super) type CopyTexFn = unsafe extern "system" fn(
    *mut ComObj,
    *const D3d12TextureCopyLocation,
    u32,
    u32,
    u32,
    *const D3d12TextureCopyLocation,
    *const c_void,
);
pub(super) type ListCloseFn = unsafe extern "system" fn(*mut ComObj) -> Hresult;
pub(super) type ExecListsFn = unsafe extern "system" fn(*mut ComObj, u32, *const *mut ComObj);
pub(super) type PresentFn = unsafe extern "system" fn(*mut ComObj, u32, u32) -> Hresult;
pub(super) type MapFn =
    unsafe extern "system" fn(*mut ComObj, u32, *const c_void, *mut *mut c_void) -> Hresult;
pub(super) type UnmapFn = unsafe extern "system" fn(*mut ComObj, u32, *const c_void);

#[repr(C)]
pub(super) struct D3d12QueryHeapDesc {
    pub(super) ty: u32,
    pub(super) count: u32,
    pub(super) node_mask: u32,
}

#[repr(C, align(16))]
#[derive(Clone, Copy)]
pub(super) struct GpuDx12UiUniforms {
    pub(super) dims_and_counts: [u32; 4],
    pub(super) atlas_and_ov_src: [u32; 4],
    pub(super) ov_dst_rect: [u32; 4],
    pub(super) ov_flags_pad: [u32; 4],
}

#[repr(C, align(16))]
#[derive(Clone, Copy)]
pub(super) struct Dx12PackedVertex {
    pub(super) position: [f32; 3],
    pub(super) u: f32,
    pub(super) normal: [f32; 3],
    pub(super) v: f32,
    pub(super) prev_position: [f32; 3],
    pub(super) pad0: f32,
}

#[repr(C, align(16))]
#[derive(Clone, Copy)]
pub(super) struct Dx12InstanceMeta {
    pub(super) normal_row0: [f32; 4],
    pub(super) normal_row1: [f32; 4],
    pub(super) normal_row2: [f32; 4],
    pub(super) prev_row0: [f32; 4],
    pub(super) prev_row1: [f32; 4],
    pub(super) prev_row2: [f32; 4],
    pub(super) first_triangle: u32,
    pub(super) material_index: u32,
    pub(super) selection_id: u32,
    pub(super) pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct RtGeomTriangles {
    pub(super) transform_3x4: u64,
    pub(super) index_format: u32,
    pub(super) vertex_format: u32,
    pub(super) index_count: u32,
    pub(super) vertex_count: u32,
    pub(super) index_buffer: u64,
    pub(super) vertex_buffer_start_address: u64,
    pub(super) vertex_buffer_stride_in_bytes: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct RtGeomDesc {
    pub(super) ty: u32,
    pub(super) flags: u32,
    pub(super) triangles: RtGeomTriangles,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct BuildRtAsInputs {
    pub(super) ty: u32,
    pub(super) flags: u32,
    pub(super) num_descs: u32,
    pub(super) descs_layout: u32,
    pub(super) descs_ptr_or_gpu_va: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct BuildRtAsDesc {
    pub(super) dest_as_data: u64,
    pub(super) inputs: BuildRtAsInputs,
    pub(super) source_as_data: u64,
    pub(super) scratch_as_data: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(super) struct RtPrebuildInfo {
    pub(super) result_max: u64,
    pub(super) build_scratch: u64,
    pub(super) update_scratch: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct RtInstanceDesc {
    pub(super) transform: [[f32; 4]; 3],
    pub(super) instance_id_and_mask: u32,
    pub(super) hit_group_and_flags: u32,
    pub(super) acceleration_structure: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct RootDescriptor {
    pub(super) shader_register: u32,
    pub(super) register_space: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) union RootParamUnion {
    pub(super) _table_pad: [usize; 2],
    pub(super) descriptor: RootDescriptor,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct RootParameter {
    pub(super) parameter_type: u32,
    pub(super) u: RootParamUnion,
    pub(super) shader_visibility: u32,
}

#[repr(C)]
pub(super) struct RootSignatureDesc {
    pub(super) num_parameters: u32,
    pub(super) p_parameters: *const RootParameter,
    pub(super) num_static_samplers: u32,
    pub(super) p_static_samplers: *const c_void,
    pub(super) flags: u32,
}

#[repr(C)]
pub(super) struct ComputePsoDesc {
    pub(super) p_root_signature: *mut ComObj,
    pub(super) cs_bytecode: *const c_void,
    pub(super) cs_bytecode_length: usize,
    pub(super) node_mask: u32,
    pub(super) cached_pso: *const c_void,
    pub(super) cached_pso_length: usize,
    pub(super) flags: u32,
}

pub(super) struct PersistentDx12Blas {
    pub(super) blas_res: usize,
    pub(super) blas_va: u64,
    pub(super) vtx_res: usize,
    pub(super) vtx_va: u64,
    pub(super) idx_res: usize,
    pub(super) idx_va: u64,
    pub(super) first_vertex: u32,
    pub(super) vertex_count: u32,
    pub(super) index_count: u32,
    pub(super) first_triangle: u32,
    pub(super) update_scratch_size: u64,
    pub(super) uvs: Vec<[f32; 2]>,
}

pub(super) struct Dx12RingSlot {
    pub(super) cmd_alloc: usize,
    pub(super) upload_res: usize,
    pub(super) upload_va: u64,
    pub(super) mapped_addr: usize,
    pub(super) upload_cap: usize,
    pub(super) dyn_stage_res: usize,
    pub(super) dyn_stage_mapped: usize,
    pub(super) dyn_stage_cap: usize,
    pub(super) tlas_res: usize,
    pub(super) tlas_va: u64,
    pub(super) tlas_scr_res: usize,
    pub(super) tlas_scr_va: u64,
    pub(super) tlas_scr_cap: u64,
    pub(super) tlas_scr_needs_uav_transition: bool,
    pub(super) query_heap: usize,
    pub(super) query_rb_res: usize,
    pub(super) query_ready: bool,
    pub(super) in_flight_fence: u64,
    pub(super) retired_objs: Vec<usize>,
}

pub(super) struct QueuedDx12AtlasTile {
    pub(super) is_ui: bool,
    pub(super) tile_index: u32,
    pub(super) tile_px: u32,
    pub(super) scaled_rgba: Vec<u8>,
}

pub(super) struct QueuedDx12BlasBuild {
    pub(super) blas_res: usize,
    pub(super) blas_va: u64,
    pub(super) vtx_res: usize,
    pub(super) vtx_va: u64,
    pub(super) vtx_stage_off: u64,
    pub(super) vtx_byte_len: u64,
    pub(super) idx_res: usize,
    pub(super) idx_va: u64,
    pub(super) idx_stage_off: u64,
    pub(super) idx_byte_len: u64,
    pub(super) vertex_count: u32,
    pub(super) index_count: u32,
    pub(super) scr_res: usize,
    pub(super) scr_va: u64,
}

pub(super) struct QueuedDx12MeshStream {
    pub(super) stage_res: usize,
    pub(super) pv_stage_off: u64,
    pub(super) pv_byte_len: u64,
    pub(super) vtx_dst_off: u64,
    pub(super) pt_stage_off: u64,
    pub(super) pt_byte_len: u64,
    pub(super) tri_dst_off: u64,
    pub(super) builds: Vec<QueuedDx12BlasBuild>,
}

pub(super) struct Dx12PendingFrameUploads {
    pub(super) deform_batch: Vec<DeformBatchEntry>,
    pub(super) deform_stage_offsets: Vec<(usize, u64, u64, u64, u64)>,
    pub(super) atlas_stage_offsets: Vec<(bool, u32, u32, u64, u64)>,
    pub(super) mesh_streams: Vec<QueuedDx12MeshStream>,
    pub(super) dyn_stage_res: *mut ComObj,
}

pub(super) struct Dx12FrameDispatchArgs {
    pub(super) slot_idx: usize,
    pub(super) render_w: u32,
    pub(super) render_h: u32,
    pub(super) use_fsr: bool,
    pub(super) cbv_va: u64,
    pub(super) inst_va: u64,
    pub(super) meta_va: u64,
    pub(super) mat_va: u64,
    pub(super) lgt_va: u64,
    pub(super) fsr_uni_va: u64,
    pub(super) run_gpu_ui: bool,
    pub(super) ui_cbv_va: u64,
    pub(super) ui_q_va: u64,
    pub(super) ui_g_va: u64,
    pub(super) ui_ov_va: u64,
    pub(super) hist_in_idx: usize,
    pub(super) hist_out_idx: usize,
}

pub(super) struct UploadBump {
    pub(super) base_ptr: usize,
    pub(super) base_va: u64,
    pub(super) cap: usize,
    pub(super) cursor: usize,
}

impl UploadBump {
    pub(super) fn push_256(&mut self, bytes: &[u8]) -> Result<u64, RhiError> {
        let aligned = (self.cursor + 255) & !255;
        let reserve = bytes.len().max(16);
        let end = aligned.saturating_add(reserve);
        if end > self.cap {
            return Err(RhiError::OutOfDeviceMemory);
        }
        if !bytes.is_empty() && self.base_ptr != 0 {
            // SAFETY: `base_ptr + aligned .. base_ptr + aligned + bytes.len()` lies inside the
            // persistently mapped `D3D12_HEAP_TYPE_UPLOAD` arena owned by the idle ring slot.
            unsafe {
                copy_nonoverlapping(
                    bytes.as_ptr(),
                    (self.base_ptr + aligned) as *mut u8,
                    bytes.len(),
                );
            }
        }
        self.cursor = end;
        Ok(self.base_va + (aligned as u64))
    }
}

pub(super) const fn make_transition_barrier(
    res: *mut ComObj,
    before: u32,
    after: u32,
) -> D3d12ResourceBarrier {
    D3d12ResourceBarrier {
        ty: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        flags: 0,
        p_resource: res,
        subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
        state_before: before,
        state_after: after,
        _pad: 0,
    }
}

pub(super) const fn make_uav_barrier(res: *mut ComObj) -> D3d12ResourceBarrier {
    D3d12ResourceBarrier {
        ty: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        flags: 0,
        p_resource: res,
        subresource: 0,
        state_before: 0,
        state_after: 0,
        _pad: 0,
    }
}

pub(super) const fn make_triangle_geom_desc(
    vertex_count: u32,
    index_count: u32,
    vtx_va: u64,
    idx_va: u64,
) -> RtGeomDesc {
    RtGeomDesc {
        ty: D3D12_RT_GEOMETRY_TYPE_TRIANGLES,
        flags: D3D12_RT_GEOMETRY_FLAG_OPAQUE,
        triangles: RtGeomTriangles {
            transform_3x4: 0,
            index_format: DXGI_FORMAT_R32_UINT,
            vertex_format: DXGI_FORMAT_R32G32B32_FLOAT,
            index_count,
            vertex_count,
            index_buffer: idx_va,
            vertex_buffer_start_address: vtx_va,
            vertex_buffer_stride_in_bytes: 12,
        },
    }
}

pub(super) fn as_pod_bytes<T: Copy>(slice: &[T]) -> &[u8] {
    if slice.is_empty() {
        return &[];
    }
    // SAFETY: `T` is a `#[repr(C)]` POD struct with explicit fields and no uninitialized padding.
    unsafe { std::slice::from_raw_parts(slice.as_ptr().cast::<u8>(), std::mem::size_of_val(slice)) }
}

pub(super) fn inverse_transpose_3x3(m: &[[f32; 4]; 3]) -> [[f32; 4]; 3] {
    let a00 = m[0][0];
    let a01 = m[0][1];
    let a02 = m[0][2];
    let a10 = m[1][0];
    let a11 = m[1][1];
    let a12 = m[1][2];
    let a20 = m[2][0];
    let a21 = m[2][1];
    let a22 = m[2][2];
    let c00 = a11 * a22 - a12 * a21;
    let c01 = -(a10 * a22 - a12 * a20);
    let c02 = a10 * a21 - a11 * a20;
    let det = a00 * c00 + a01 * c01 + a02 * c02;
    if det.abs() < 1e-8 {
        return [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ];
    }
    let inv = 1.0 / det;
    [
        [c00 * inv, c01 * inv, c02 * inv, 0.0],
        [
            -(a01 * a22 - a02 * a21) * inv,
            (a00 * a22 - a02 * a20) * inv,
            -(a00 * a21 - a01 * a20) * inv,
            0.0,
        ],
        [
            (a01 * a12 - a02 * a11) * inv,
            -(a00 * a12 - a02 * a10) * inv,
            (a00 * a11 - a01 * a10) * inv,
            0.0,
        ],
    ]
}

pub(super) fn scale_dx12_tile_rgba(tile_px: u32, src_w: u32, src_h: u32, rgba8: &[u8]) -> Vec<u8> {
    let tp = tile_px.max(1) as usize;
    let sw = src_w.max(1) as usize;
    let sh = src_h.max(1) as usize;
    let mut out = vec![255u8; tp * tp * 4];
    if rgba8.len() < sw * sh * 4 {
        return out;
    }
    for py in 0..tp {
        let sy = (py * sh / tp).min(sh - 1);
        for px in 0..tp {
            let sx = (px * sw / tp).min(sw - 1);
            let si = (sy * sw + sx) * 4;
            let di = (py * tp + px) * 4;
            out[di..di + 4].copy_from_slice(&rgba8[si..si + 4]);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::{align_d3d12_row_pitch, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT};

    #[test]
    fn d3d12_row_pitch_aligns_to_256_bytes() {
        assert_eq!(D3D12_TEXTURE_DATA_PITCH_ALIGNMENT, 256);
        assert_eq!(align_d3d12_row_pitch(0), 0);
        assert_eq!(align_d3d12_row_pitch(1), 256);
        assert_eq!(align_d3d12_row_pitch(64), 256);
        assert_eq!(align_d3d12_row_pitch(65), 512);
        assert_eq!(align_d3d12_row_pitch(800), 3_328);
        assert_eq!(align_d3d12_row_pitch(1366), 5_632);
        assert_eq!(align_d3d12_row_pitch(1920), 7_680);
        assert_eq!(align_d3d12_row_pitch(2560), 10_240);
        for w in [1u32, 17, 63, 64, 65, 800, 1280, 1366, 1920, 2560, 3840] {
            let p = align_d3d12_row_pitch(w);
            assert_eq!(p % 256, 0, "width {w} pitch {p} not 256B aligned");
            assert!(p >= w * 4);
            assert!(p - w * 4 < 256);
        }
    }
}
