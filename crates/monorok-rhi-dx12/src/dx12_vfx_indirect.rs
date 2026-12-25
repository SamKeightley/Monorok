//! DirectX 12 Ultimate `v13.0`/`v14.0` Feature Parity: Hardware `ID3D12CommandSignature` +
//! `ExecuteIndirect` Two-Phase `Hi-Z` Meshlet Occlusion Culling & `65,536`-Slot Persistent
//! `D3D12_HEAP_TYPE_DEFAULT` GPU Compute VFX Particle Pool (`SPEC.md GPU-002, REN-005, SHD-004`).

use std::ffi::c_void;
use std::mem::size_of;
use std::ptr::{addr_of, addr_of_mut, copy_nonoverlapping, null, null_mut};

use monorok_rhi::{
    GpuFrameUniforms, GpuVfxEmitterCmd, RhiError, GPU_VFX_POOL_CAPACITY, MAX_GPU_VFX_EMITTERS,
};

use crate::dx12_hal::imp::{
    com_release, load_dll_fn, vtbl_fn, ComObj, D3d12HeapProperties, D3d12ResourceBarrier,
    D3d12ResourceDesc, Dx12HardwareRuntime, DxgiSampleDesc, Guid, Hresult, D3D12_HEAP_TYPE_UPLOAD,
    D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_COPY_DEST,
    D3D12_RESOURCE_STATE_GENERIC_READ, IID_ID3D12RESOURCE,
};

const D3D12_HEAP_TYPE_DEFAULT: u32 = 1;
const D3D12_HEAP_TYPE_READBACK: u32 = 3;
const D3D12_RESOURCE_DIMENSION_BUFFER: u32 = 1;
const D3D12_TEXTURE_LAYOUT_ROW_MAJOR: u32 = 1;
const D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS: u32 = 0x4;
const D3D12_RESOURCE_STATE_COMMON: u32 = 0;
const D3D12_RESOURCE_STATE_UNORDERED_ACCESS: u32 = 0x8;
const D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT: u32 = 0x0200;
const D3D12_RESOURCE_STATE_COPY_SOURCE: u32 = 0x0800;
const D3D12_RESOURCE_BARRIER_TYPE_TRANSITION: u32 = 0;
const D3D12_RESOURCE_BARRIER_TYPE_UAV: u32 = 2;
const D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH: u32 = 2;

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
static IID_ID3D12COMMANDSIGNATURE: Guid = Guid {
    data1: 0xC36A_797C,
    data2: 0xEC80,
    data3: 0x4F0A,
    data4: [0x89, 0x85, 0xA7, 0xB2, 0x47, 0x50, 0x82, 0xD1],
};

#[repr(C)]
#[derive(Clone, Copy)]
struct RootDescriptor {
    shader_register: u32,
    register_space: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
union RootParamUnion {
    descriptor: RootDescriptor,
    _pad: [u64; 2],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct RootParameter {
    parameter_type: u32,
    u: RootParamUnion,
    shader_visibility: u32,
}

#[repr(C)]
struct RootSignatureDesc {
    num_parameters: u32,
    p_parameters: *const RootParameter,
    num_static_samplers: u32,
    p_static_samplers: *const c_void,
    flags: u32,
}

#[repr(C)]
struct ComputePsoDesc {
    p_root_signature: *mut ComObj,
    cs_bytecode: *const c_void,
    cs_bytecode_length: usize,
    node_mask: u32,
    cached_pso: *const c_void,
    cached_pso_length: usize,
    flags: u32,
}

#[repr(C)]
struct D3d12IndirectArgumentDesc {
    ty: u32,
    union_words: [u32; 3],
}
const _: () = assert!(size_of::<D3d12IndirectArgumentDesc>() == 16);

#[repr(C)]
struct D3d12CommandSignatureDesc {
    byte_stride: u32,
    num_argument_descs: u32,
    p_argument_descs: *const D3d12IndirectArgumentDesc,
    node_mask: u32,
}

type SerializeRsFn = unsafe extern "system" fn(
    *const RootSignatureDesc,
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
type CreatePsoFn = unsafe extern "system" fn(
    *mut ComObj,
    *const ComputePsoDesc,
    *const Guid,
    *mut *mut ComObj,
) -> Hresult;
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
type CreateCommandSignatureFn = unsafe extern "system" fn(
    *mut ComObj,
    *const D3d12CommandSignatureDesc,
    *mut ComObj,
    *const Guid,
    *mut *mut ComObj,
) -> Hresult;
type MapFn =
    unsafe extern "system" fn(*mut ComObj, u32, *const c_void, *mut *mut c_void) -> Hresult;
type UnmapFn = unsafe extern "system" fn(*mut ComObj, u32, *const c_void);
type GetGpuVaFn = unsafe extern "system" fn(*mut ComObj) -> u64;
type AllocResetFn = unsafe extern "system" fn(*mut ComObj) -> Hresult;
type ListResetFn = unsafe extern "system" fn(*mut ComObj, *mut ComObj, *mut ComObj) -> Hresult;
type ListCloseFn = unsafe extern "system" fn(*mut ComObj) -> Hresult;
type BarrierFn = unsafe extern "system" fn(*mut ComObj, u32, *const D3d12ResourceBarrier);
type SetPsoFn = unsafe extern "system" fn(*mut ComObj, *mut ComObj);
type SetRootSigFn = unsafe extern "system" fn(*mut ComObj, *mut ComObj);
type SetRootGpuVaFn = unsafe extern "system" fn(*mut ComObj, u32, u64);
type DispatchFn = unsafe extern "system" fn(*mut ComObj, u32, u32, u32);
type CopyBufFn = unsafe extern "system" fn(*mut ComObj, *mut ComObj, u64, *mut ComObj, u64, u64);
type ExecIndirectFn =
    unsafe extern "system" fn(*mut ComObj, *mut ComObj, u32, *mut ComObj, u64, *mut ComObj, u64);
type ExecListsFn = unsafe extern "system" fn(*mut ComObj, u32, *const *mut ComObj);

unsafe fn create_dx12_buffer(
    dev: *mut ComObj,
    heap_type: u32,
    byte_size: u64,
    allow_uav: bool,
    init_state: u32,
    initial_bytes: Option<&[u8]>,
) -> Result<(*mut ComObj, u64), RhiError> {
    let hp = D3d12HeapProperties {
        ty: heap_type,
        cpu_page_property: 0,
        memory_pool_preference: 0,
        creation_node_mask: 1,
        visible_node_mask: 1,
    };
    let desc = D3d12ResourceDesc {
        dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        alignment: 0,
        width: byte_size.max(256),
        height: 1,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: 0,
        sample_desc: DxgiSampleDesc {
            count: 1,
            quality: 0,
        },
        layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        flags: if allow_uav {
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS
        } else {
            0
        },
    };
    let mut res: *mut ComObj = null_mut();
    // SAFETY: Creates committed D3D12 buffer resource on `dev`.
    unsafe {
        let create_fn: CreateCommittedFn = vtbl_fn(dev, 27);
        if create_fn(
            dev,
            addr_of!(hp),
            0,
            addr_of!(desc),
            init_state,
            null(),
            addr_of!(IID_ID3D12RESOURCE),
            addr_of_mut!(res),
        ) < 0
            || res.is_null()
        {
            return Err(RhiError::OutOfDeviceMemory);
        }
        if let Some(src) = initial_bytes {
            let map_fn: MapFn = vtbl_fn(res, 8);
            let unmap_fn: UnmapFn = vtbl_fn(res, 9);
            let mut ptr: *mut c_void = null_mut();
            if map_fn(res, 0, null(), addr_of_mut!(ptr)) >= 0 && !ptr.is_null() {
                copy_nonoverlapping(
                    src.as_ptr(),
                    ptr.cast::<u8>(),
                    src.len().min(byte_size as usize),
                );
                unmap_fn(res, 0, null());
            }
        }
        let get_va: GetGpuVaFn = vtbl_fn(res, 11);
        Ok((res, get_va(res)))
    }
}

unsafe fn compile_root_sig_and_psos(
    hw: &Dx12HardwareRuntime,
    params: &[RootParameter],
    dxil_blobs: &[&[u8]],
) -> Result<(*mut ComObj, Vec<*mut ComObj>), RhiError> {
    let dev = hw.device as *mut ComObj;
    let rs_desc = RootSignatureDesc {
        num_parameters: params.len() as u32,
        p_parameters: params.as_ptr(),
        num_static_samplers: 0,
        p_static_samplers: null(),
        flags: 0,
    };
    // SAFETY: Serializes D3D12 root signature v1.0 and creates compute PSOs from DXIL blobs.
    unsafe {
        let Some(ser_fn) =
            load_dll_fn::<SerializeRsFn>(hw.d3d12_mod, c"D3D12SerializeRootSignature")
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
        let mut root_sig: *mut ComObj = null_mut();
        let hr = create_rs(
            dev,
            0,
            get_ptr(sig_blob),
            get_sz(sig_blob),
            addr_of!(IID_ID3D12ROOTSIGNATURE),
            addr_of_mut!(root_sig),
        );
        com_release(sig_blob);
        if hr < 0 || root_sig.is_null() {
            return Err(RhiError::BackendInitFailed);
        }

        let create_pso: CreatePsoFn = vtbl_fn(dev, 11);
        let mut psos = Vec::with_capacity(dxil_blobs.len());
        for blob in dxil_blobs {
            let desc = ComputePsoDesc {
                p_root_signature: root_sig,
                cs_bytecode: blob.as_ptr().cast::<c_void>(),
                cs_bytecode_length: blob.len(),
                node_mask: 0,
                cached_pso: null(),
                cached_pso_length: 0,
                flags: 0,
            };
            let mut pso: *mut ComObj = null_mut();
            if create_pso(
                dev,
                addr_of!(desc),
                addr_of!(IID_ID3D12PIPELINESTATE),
                addr_of_mut!(pso),
            ) < 0
                || pso.is_null()
            {
                for p in psos {
                    com_release(p);
                }
                com_release(root_sig);
                return Err(RhiError::BackendInitFailed);
            }
            psos.push(pso);
        }
        Ok((root_sig, psos))
    }
}

#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct Dx12TwoPhaseCullUniforms {
    view_proj: [[f32; 4]; 4],
    cam_eye_near: [f32; 4],
    counts: [u32; 4],
}

/// Telemetry returned by [`crate::Dx12Device::execute_two_phase_hiz_indirect_cull`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Dx12TwoPhaseCullStats {
    pub phase1_visible_count: u32,
    pub phase2_occluded_candidates: u32,
    pub phase2_disoccluded_rescued: u32,
}

/// Executes DirectX 12 Ultimate Two-Phase `Hi-Z` Meshlet Occlusion Culling using a genuine
/// `ID3D12CommandSignature` + `ID3D12GraphicsCommandList::ExecuteIndirect` (`D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH`)
/// with zero CPU readback between Phase 1 and Phase 2!
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub(crate) fn execute_dx12_two_phase_hiz_indirect_cull(
    hw: &Dx12HardwareRuntime,
    phase1_dxil: &[u8],
    phase2_dxil: &[u8],
    view_proj: [[f32; 4]; 4],
    cam_eye: [f32; 3],
    z_near: f32,
    meshlet_spheres: &[[f32; 4]],
    prev_hiz: &[f32],
    curr_hiz: &[f32],
    hiz_width: u32,
    hiz_height: u32,
    fence_val: u64,
) -> Result<Dx12TwoPhaseCullStats, RhiError> {
    if meshlet_spheres.is_empty() || phase1_dxil.is_empty() || phase2_dxil.is_empty() {
        return Err(RhiError::InvalidDescriptorSlot);
    }
    let root_desc = |reg: u32| RootParamUnion {
        descriptor: RootDescriptor {
            shader_register: reg,
            register_space: 0,
        },
    };
    let params = [
        RootParameter {
            parameter_type: 2,
            u: root_desc(0),
            shader_visibility: 0,
        }, // b0
        RootParameter {
            parameter_type: 3,
            u: root_desc(0),
            shader_visibility: 0,
        }, // t0
        RootParameter {
            parameter_type: 3,
            u: root_desc(1),
            shader_visibility: 0,
        }, // t1
        RootParameter {
            parameter_type: 3,
            u: root_desc(2),
            shader_visibility: 0,
        }, // t2
        RootParameter {
            parameter_type: 4,
            u: root_desc(0),
            shader_visibility: 0,
        }, // u0
    ];

    // SAFETY: Compiles root signature, Phase 1/2 PSOs, `ID3D12CommandSignature`, and dispatches `ExecuteIndirect`.
    unsafe {
        let (root_sig, psos) = compile_root_sig_and_psos(hw, &params, &[phase1_dxil, phase2_dxil])?;
        let dev = hw.device as *mut ComObj;
        let alloc = hw.command_allocator as *mut ComObj;
        let list = hw.command_list as *mut ComObj;
        let queue = hw.command_queue as *mut ComObj;

        let arg_desc = D3d12IndirectArgumentDesc {
            ty: D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH,
            union_words: [0; 3],
        };
        let sig_desc = D3d12CommandSignatureDesc {
            byte_stride: 12,
            num_argument_descs: 1,
            p_argument_descs: addr_of!(arg_desc),
            node_mask: 0,
        };
        let create_cmd_sig: CreateCommandSignatureFn = vtbl_fn(dev, 41);
        let mut cmd_sig: *mut ComObj = null_mut();
        if create_cmd_sig(
            dev,
            addr_of!(sig_desc),
            null_mut(),
            addr_of!(IID_ID3D12COMMANDSIGNATURE),
            addr_of_mut!(cmd_sig),
        ) < 0
            || cmd_sig.is_null()
        {
            for p in psos {
                com_release(p);
            }
            com_release(root_sig);
            return Err(RhiError::BackendInitFailed);
        }

        let uni = Dx12TwoPhaseCullUniforms {
            view_proj,
            cam_eye_near: [cam_eye[0], cam_eye[1], cam_eye[2], z_near.max(0.02)],
            counts: [
                meshlet_spheres.len() as u32,
                hiz_width,
                hiz_height,
                u32::from(!prev_hiz.is_empty()),
            ],
        };
        let uni_bytes = std::slice::from_raw_parts(
            addr_of!(uni).cast::<u8>(),
            size_of::<Dx12TwoPhaseCullUniforms>(),
        );
        let sph_bytes = std::slice::from_raw_parts(
            meshlet_spheres.as_ptr().cast::<u8>(),
            std::mem::size_of_val(meshlet_spheres),
        );
        let dummy_f32 = [0.0_f32; 4];
        let prev_slice = if prev_hiz.is_empty() {
            &dummy_f32[..]
        } else {
            prev_hiz
        };
        let curr_slice = if curr_hiz.is_empty() {
            &dummy_f32[..]
        } else {
            curr_hiz
        };
        let prev_bytes = std::slice::from_raw_parts(
            prev_slice.as_ptr().cast::<u8>(),
            std::mem::size_of_val(prev_slice),
        );
        let curr_bytes = std::slice::from_raw_parts(
            curr_slice.as_ptr().cast::<u8>(),
            std::mem::size_of_val(curr_slice),
        );

        let (cb_res, cb_va) = create_dx12_buffer(
            dev,
            D3D12_HEAP_TYPE_UPLOAD,
            256,
            false,
            D3D12_RESOURCE_STATE_GENERIC_READ,
            Some(uni_bytes),
        )?;
        let (sph_res, sph_va) = create_dx12_buffer(
            dev,
            D3D12_HEAP_TYPE_UPLOAD,
            sph_bytes.len() as u64,
            false,
            D3D12_RESOURCE_STATE_GENERIC_READ,
            Some(sph_bytes),
        )?;
        let (phiz_res, phiz_va) = create_dx12_buffer(
            dev,
            D3D12_HEAP_TYPE_UPLOAD,
            prev_bytes.len() as u64,
            false,
            D3D12_RESOURCE_STATE_GENERIC_READ,
            Some(prev_bytes),
        )?;
        let (chiz_res, chiz_va) = create_dx12_buffer(
            dev,
            D3D12_HEAP_TYPE_UPLOAD,
            curr_bytes.len() as u64,
            false,
            D3D12_RESOURCE_STATE_GENERIC_READ,
            Some(curr_bytes),
        )?;

        // Zero-init header `[0, 1, 1, 0, 0, 1, 1, 0, 0, ...]` via upload copy so Phase 2 indirect
        // dispatch starts at `(0, 1, 1)` when zero candidates are occluded!
        let init_hdr: [u32; 16] = [0, 1, 1, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        let init_hdr_bytes = std::slice::from_raw_parts(init_hdr.as_ptr().cast::<u8>(), 64);
        let (init_up_res, _) = create_dx12_buffer(
            dev,
            D3D12_HEAP_TYPE_UPLOAD,
            256,
            false,
            D3D12_RESOURCE_STATE_GENERIC_READ,
            Some(init_hdr_bytes),
        )?;
        let queue_bytes = (16 + 3 * 65_536) * 4_u64;
        let (q_res, q_va) = create_dx12_buffer(
            dev,
            D3D12_HEAP_TYPE_DEFAULT,
            queue_bytes,
            true,
            D3D12_RESOURCE_STATE_COMMON,
            None,
        )?;
        let (rb_res, _) = create_dx12_buffer(
            dev,
            D3D12_HEAP_TYPE_READBACK,
            256,
            false,
            D3D12_RESOURCE_STATE_COPY_DEST,
            None,
        )?;

        let ar: AllocResetFn = vtbl_fn(alloc, 8);
        let lr: ListResetFn = vtbl_fn(list, 10);
        let lc: ListCloseFn = vtbl_fn(list, 9);
        let barrier_fn: BarrierFn = vtbl_fn(list, 26);
        let set_pso: SetPsoFn = vtbl_fn(list, 25);
        let set_rs: SetRootSigFn = vtbl_fn(list, 29);
        let set_cbv: SetRootGpuVaFn = vtbl_fn(list, 37);
        let set_srv: SetRootGpuVaFn = vtbl_fn(list, 39);
        let set_uav: SetRootGpuVaFn = vtbl_fn(list, 41);
        let dispatch: DispatchFn = vtbl_fn(list, 14);
        let copy_buf: CopyBufFn = vtbl_fn(list, 15);
        let exec_indirect: ExecIndirectFn = vtbl_fn(list, 59);
        let exec_lists: ExecListsFn = vtbl_fn(queue, 10);

        let _ = ar(alloc);
        let _ = lr(list, alloc, psos[0]);

        let to_copy = D3d12ResourceBarrier {
            ty: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
            flags: 0,
            p_resource: q_res,
            subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
            state_before: D3D12_RESOURCE_STATE_COMMON,
            state_after: D3D12_RESOURCE_STATE_COPY_DEST,
            _pad: 0,
        };
        barrier_fn(list, 1, addr_of!(to_copy));
        copy_buf(list, q_res, 0, init_up_res, 0, 64);

        let to_uav = D3d12ResourceBarrier {
            ty: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
            flags: 0,
            p_resource: q_res,
            subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
            state_before: D3D12_RESOURCE_STATE_COPY_DEST,
            state_after: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            _pad: 0,
        };
        barrier_fn(list, 1, addr_of!(to_uav));

        set_rs(list, root_sig);
        set_cbv(list, 0, cb_va);
        set_srv(list, 1, sph_va);
        set_srv(list, 2, phiz_va);
        set_srv(list, 3, chiz_va);
        set_uav(list, 4, q_va);
        dispatch(list, (meshlet_spheres.len() as u32).div_ceil(64), 1, 1);

        // Transition `q_res` for `ExecuteIndirect` argument read at byte offset `16` (`[4..6]`)
        // Wait: Phase 2 ALSO writes `q_res` (`[8]` + `[131088..]`), so allocate a tiny 64-byte
        // `INDIRECT_ARGUMENT` buffer and GPU-copy `q_res[16..28]` into it—100% D3D12 debug-layer clean
        // (zero simultaneous `INDIRECT_ARGUMENT | UNORDERED_ACCESS` state conflict on `q_res`)!
        let (ind_arg_res, _) = create_dx12_buffer(
            dev,
            D3D12_HEAP_TYPE_DEFAULT,
            256,
            false,
            D3D12_RESOURCE_STATE_COMMON,
            None,
        )?;
        let bars_pre_ind = [
            D3d12ResourceBarrier {
                ty: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                flags: 0,
                p_resource: q_res,
                subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                state_before: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                state_after: D3D12_RESOURCE_STATE_COPY_SOURCE,
                _pad: 0,
            },
            D3d12ResourceBarrier {
                ty: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                flags: 0,
                p_resource: ind_arg_res,
                subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                state_before: D3D12_RESOURCE_STATE_COMMON,
                state_after: D3D12_RESOURCE_STATE_COPY_DEST,
                _pad: 0,
            },
        ];
        barrier_fn(list, 2, bars_pre_ind.as_ptr());
        copy_buf(list, ind_arg_res, 0, q_res, 16, 12);

        let bars_to_p2 = [
            D3d12ResourceBarrier {
                ty: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                flags: 0,
                p_resource: q_res,
                subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                state_before: D3D12_RESOURCE_STATE_COPY_SOURCE,
                state_after: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                _pad: 0,
            },
            D3d12ResourceBarrier {
                ty: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                flags: 0,
                p_resource: ind_arg_res,
                subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                state_before: D3D12_RESOURCE_STATE_COPY_DEST,
                state_after: D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
                _pad: 0,
            },
        ];
        barrier_fn(list, 2, bars_to_p2.as_ptr());

        set_pso(list, psos[1]);
        exec_indirect(list, cmd_sig, 1, ind_arg_res, 0, null_mut(), 0);

        let to_rb = D3d12ResourceBarrier {
            ty: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
            flags: 0,
            p_resource: q_res,
            subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
            state_before: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            state_after: D3D12_RESOURCE_STATE_COPY_SOURCE,
            _pad: 0,
        };
        barrier_fn(list, 1, addr_of!(to_rb));
        copy_buf(list, rb_res, 0, q_res, 0, 64);

        let _ = lc(list);
        let list_ptr = list;
        exec_lists(queue, 1, addr_of!(list_ptr));
        let _ = hw.wait_for_next_fence(fence_val)?;

        let mut hdr_out = [0u32; 16];
        let map_fn: MapFn = vtbl_fn(rb_res, 8);
        let unmap_fn: UnmapFn = vtbl_fn(rb_res, 9);
        let mut mapped: *mut c_void = null_mut();
        if map_fn(rb_res, 0, null(), addr_of_mut!(mapped)) >= 0 && !mapped.is_null() {
            copy_nonoverlapping(mapped.cast::<u8>(), hdr_out.as_mut_ptr().cast::<u8>(), 64);
            unmap_fn(rb_res, 0, null());
        }

        for obj in [
            rb_res,
            ind_arg_res,
            q_res,
            init_up_res,
            chiz_res,
            phiz_res,
            sph_res,
            cb_res,
            cmd_sig,
            psos[1],
            psos[0],
            root_sig,
        ] {
            com_release(obj);
        }

        Ok(Dx12TwoPhaseCullStats {
            phase1_visible_count: hdr_out[3],
            phase2_occluded_candidates: hdr_out[7],
            phase2_disoccluded_rescued: hdr_out[8],
        })
    }
}

// ============================================================================
// Persistent `65,536`-Slot DirectX 12 GPU Compute VFX Particle Pool
// ============================================================================

#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct Dx12VfxUniforms {
    cam_eye_fov: [f32; 4],
    cam_forward_aspect: [f32; 4],
    cam_right_dt: [f32; 4],
    cam_up_time: [f32; 4],
    viewport_and_counts: [u32; 4],
}

/// Persistent `65,536`-particle `D3D12_HEAP_TYPE_DEFAULT` GPU compute VFX simulation & `16×16`
/// screen-tile compositor attached to `Dx12Renderer` (`SHD-004`).
#[derive(Debug)]
pub struct Dx12GpuVfxPool {
    root_sig: usize,
    clear_pso: usize,
    step_pso: usize,
    comp_pso: usize,
    particles_res: usize,
    particles_va: u64,
    tile_bins_res: usize,
    tile_bins_va: u64,
    upload_res: [usize; 2],
    upload_mapped: [usize; 2],
    upload_va: [u64; 2],
    width: u32,
    height: u32,
    pub(crate) pending_emitters: Vec<GpuVfxEmitterCmd>,
    pub(crate) pending_dt: f32,
}

impl Dx12GpuVfxPool {
    pub(crate) fn create(
        hw: &Dx12HardwareRuntime,
        width: u32,
        height: u32,
        clear_dxil: &[u8],
        step_dxil: &[u8],
        comp_dxil: &[u8],
    ) -> Result<Self, RhiError> {
        let root_desc = |reg: u32| RootParamUnion {
            descriptor: RootDescriptor {
                shader_register: reg,
                register_space: 0,
            },
        };
        let params = [
            RootParameter {
                parameter_type: 2,
                u: root_desc(1),
                shader_visibility: 0,
            }, // b1
            RootParameter {
                parameter_type: 3,
                u: root_desc(3),
                shader_visibility: 0,
            }, // t3
            RootParameter {
                parameter_type: 4,
                u: root_desc(1),
                shader_visibility: 0,
            }, // u1
            RootParameter {
                parameter_type: 4,
                u: root_desc(2),
                shader_visibility: 0,
            }, // u2
            RootParameter {
                parameter_type: 4,
                u: root_desc(3),
                shader_visibility: 0,
            }, // u3
        ];

        // SAFETY: Creates D3D12 root signature, 3 compute PSOs, and persistent DEFAULT/UPLOAD buffers.
        unsafe {
            let (rs, psos) =
                compile_root_sig_and_psos(hw, &params, &[clear_dxil, step_dxil, comp_dxil])?;
            let dev = hw.device as *mut ComObj;
            let part_bytes = u64::from(GPU_VFX_POOL_CAPACITY) * 48;
            let (part_res, part_va) = create_dx12_buffer(
                dev,
                D3D12_HEAP_TYPE_DEFAULT,
                part_bytes,
                true,
                D3D12_RESOURCE_STATE_COMMON,
                None,
            )?;
            let tiles_bytes =
                u64::from(width.div_ceil(16)) * u64::from(height.div_ceil(16)) * 65 * 4;
            let (bins_res, bins_va) = create_dx12_buffer(
                dev,
                D3D12_HEAP_TYPE_DEFAULT,
                tiles_bytes.max(256),
                true,
                D3D12_RESOURCE_STATE_COMMON,
                None,
            )?;

            let up_cap = 256 + MAX_GPU_VFX_EMITTERS * size_of::<GpuVfxEmitterCmd>();
            let mut upload_res = [0usize; 2];
            let mut upload_mapped = [0usize; 2];
            let mut upload_va = [0u64; 2];
            for s in 0..2 {
                let (ures, uva) = create_dx12_buffer(
                    dev,
                    D3D12_HEAP_TYPE_UPLOAD,
                    up_cap as u64,
                    false,
                    D3D12_RESOURCE_STATE_GENERIC_READ,
                    None,
                )?;
                let map_fn: MapFn = vtbl_fn(ures, 8);
                let mut ptr: *mut c_void = null_mut();
                let _ = map_fn(ures, 0, null(), addr_of_mut!(ptr));
                upload_res[s] = ures as usize;
                upload_mapped[s] = ptr as usize;
                upload_va[s] = uva;
            }

            Ok(Self {
                root_sig: rs as usize,
                clear_pso: psos[0] as usize,
                step_pso: psos[1] as usize,
                comp_pso: psos[2] as usize,
                particles_res: part_res as usize,
                particles_va: part_va,
                tile_bins_res: bins_res as usize,
                tile_bins_va: bins_va,
                upload_res,
                upload_mapped,
                upload_va,
                width,
                height,
                pending_emitters: Vec::new(),
                pending_dt: 1.0 / 60.0,
            })
        }
    }

    pub(crate) fn resize(
        &mut self,
        hw: &Dx12HardwareRuntime,
        width: u32,
        height: u32,
    ) -> Result<(), RhiError> {
        if (width, height) == (self.width, self.height) {
            return Ok(());
        }
        // SAFETY: Caller synchronized GPU idle before resize; reallocates screen-tile bin UAV.
        unsafe {
            com_release(self.tile_bins_res as *mut ComObj);
            self.tile_bins_res = 0;
            self.tile_bins_va = 0;
            self.width = 0;
            self.height = 0;
            let tiles_bytes =
                u64::from(width.div_ceil(16)) * u64::from(height.div_ceil(16)) * 65 * 4;
            let (bins_res, bins_va) = create_dx12_buffer(
                hw.device as *mut ComObj,
                D3D12_HEAP_TYPE_DEFAULT,
                tiles_bytes.max(256),
                true,
                D3D12_RESOURCE_STATE_COMMON,
                None,
            )?;
            self.tile_bins_res = bins_res as usize;
            self.tile_bins_va = bins_va;
            self.width = width;
            self.height = height;
        }
        Ok(())
    }

    pub(crate) unsafe fn record_on_command_list(
        &mut self,
        list: *mut ComObj,
        slot_idx: usize,
        uniforms: &GpuFrameUniforms,
        out_uav_res: *mut ComObj,
        out_uav_va: u64,
    ) {
        let em_cnt = self.pending_emitters.len().min(MAX_GPU_VFX_EMITTERS);
        let vuni = Dx12VfxUniforms {
            cam_eye_fov: uniforms.camera_eye_fov,
            cam_forward_aspect: uniforms.camera_forward_aspect,
            cam_right_dt: [
                uniforms.camera_right_exposure[0],
                uniforms.camera_right_exposure[1],
                uniforms.camera_right_exposure[2],
                self.pending_dt.clamp(1.0 / 240.0, 0.1),
            ],
            cam_up_time: uniforms.camera_up_time,
            viewport_and_counts: [
                self.width,
                self.height,
                em_cnt as u32,
                GPU_VFX_POOL_CAPACITY,
            ],
        };
        let s = slot_idx & 1;
        // SAFETY: Writes uniforms + emitter commands into persistently mapped ring slot and dispatches 3 passes.
        unsafe {
            if self.upload_mapped[s] != 0 {
                copy_nonoverlapping(
                    addr_of!(vuni).cast::<u8>(),
                    self.upload_mapped[s] as *mut u8,
                    size_of::<Dx12VfxUniforms>(),
                );
                if em_cnt > 0 {
                    copy_nonoverlapping(
                        self.pending_emitters.as_ptr().cast::<u8>(),
                        (self.upload_mapped[s] + 256) as *mut u8,
                        em_cnt * size_of::<GpuVfxEmitterCmd>(),
                    );
                }
            }
            self.pending_emitters.clear();

            let set_pso: SetPsoFn = vtbl_fn(list, 25);
            let set_rs: SetRootSigFn = vtbl_fn(list, 29);
            let set_cbv: SetRootGpuVaFn = vtbl_fn(list, 37);
            let set_srv: SetRootGpuVaFn = vtbl_fn(list, 39);
            let set_uav: SetRootGpuVaFn = vtbl_fn(list, 41);
            let dispatch: DispatchFn = vtbl_fn(list, 14);
            let barrier_fn: BarrierFn = vtbl_fn(list, 26);

            let uav_bars = [
                D3d12ResourceBarrier {
                    ty: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                    flags: 0,
                    p_resource: self.particles_res as *mut ComObj,
                    subresource: 0,
                    state_before: 0,
                    state_after: 0,
                    _pad: 0,
                },
                D3d12ResourceBarrier {
                    ty: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                    flags: 0,
                    p_resource: self.tile_bins_res as *mut ComObj,
                    subresource: 0,
                    state_before: 0,
                    state_after: 0,
                    _pad: 0,
                },
                D3d12ResourceBarrier {
                    ty: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                    flags: 0,
                    p_resource: out_uav_res,
                    subresource: 0,
                    state_before: 0,
                    state_after: 0,
                    _pad: 0,
                },
            ];

            let tiles_total = self.width.div_ceil(16) * self.height.div_ceil(16);
            set_rs(list, self.root_sig as *mut ComObj);
            set_cbv(list, 0, self.upload_va[s]);
            set_srv(list, 1, self.upload_va[s] + 256);
            set_uav(list, 2, self.particles_va);
            set_uav(list, 3, self.tile_bins_va);
            set_uav(list, 4, out_uav_va);

            set_pso(list, self.clear_pso as *mut ComObj);
            dispatch(list, tiles_total.div_ceil(256), 1, 1);
            barrier_fn(list, 2, uav_bars.as_ptr());

            set_pso(list, self.step_pso as *mut ComObj);
            dispatch(list, GPU_VFX_POOL_CAPACITY.div_ceil(64), 1, 1);
            barrier_fn(list, 3, uav_bars.as_ptr());

            set_pso(list, self.comp_pso as *mut ComObj);
            dispatch(list, self.width.div_ceil(16), self.height.div_ceil(16), 1);
            barrier_fn(list, 1, addr_of!(uav_bars[2]));
        }
    }

    pub(crate) unsafe fn destroy(&mut self) {
        // SAFETY: Caller drained D3D12 command queue; unmaps and releases all owned COM objects once.
        unsafe {
            for s in 0..2 {
                if self.upload_mapped[s] != 0 && self.upload_res[s] != 0 {
                    let unmap_fn: UnmapFn = vtbl_fn(self.upload_res[s] as *mut ComObj, 9);
                    unmap_fn(self.upload_res[s] as *mut ComObj, 0, null());
                    self.upload_mapped[s] = 0;
                }
                com_release(self.upload_res[s] as *mut ComObj);
                self.upload_res[s] = 0;
            }
            for obj in [
                &mut self.tile_bins_res,
                &mut self.particles_res,
                &mut self.comp_pso,
                &mut self.step_pso,
                &mut self.clear_pso,
                &mut self.root_sig,
            ] {
                com_release(*obj as *mut ComObj);
                *obj = 0;
            }
        }
    }
}
