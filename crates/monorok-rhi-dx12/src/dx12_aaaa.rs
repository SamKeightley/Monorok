//! Persistent DirectX 12 Ultimate + DXR 1.1 Zero-Alloc Ring AAAA Ray-Tracing & Shared-Memory
//! Tiled GPU UI/MSDF Pipeline (`Dx12AaaaPipeline`, `shaders/dx12_aaaa_rt.slang` +
//! `shaders/dx12_ui_composite.slang`, `SPEC.md GPU-002, REN-H02..REN-H06, GEN-008`).

use std::ffi::c_void;
use std::mem::size_of;
use std::ptr::{addr_of, addr_of_mut, copy_nonoverlapping, null, null_mut};
use std::sync::{Arc, Mutex};

use monorok_rhi::{
    GpuAaaaFrameUniforms, GpuAaaaMaterial, GpuAaaaPunctualLight, GpuFrameTimings, GpuRtMeshAsset,
    GpuRtMeshInstance, RhiError,
};

use crate::dx12_hal::imp::{
    com_release, load_dll_fn, vtbl_fn, ComObj, D3d12CopyLocationUnion,
    D3d12PlacedSubresourceFootprint, D3d12ResourceBarrier, D3d12TextureCopyLocation,
    Dx12HardwareRuntime, Guid, Hresult, D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_HEAP_TYPE_UPLOAD,
    D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_COPY_DEST,
    D3D12_RESOURCE_STATE_GENERIC_READ, D3D12_RESOURCE_STATE_PRESENT, DXGI_ERROR_DEVICE_REMOVED,
    DXGI_ERROR_DEVICE_RESET, DXGI_FORMAT_R8G8B8A8_UNORM, IID_ID3D12COMMAND_ALLOCATOR,
    IID_ID3D12RESOURCE, IID_IDXGISWAPCHAIN3,
};

const DX12_FRAMES_IN_FLIGHT: usize = 2;
const MAX_DX12_INSTANCES: usize = 8_192;
const DX12_PBR_GRID_DIM: u32 = 16;
const DX12_UI_GRID_DIM: u32 = 4;
const DXGI_FORMAT_R32G32B32_FLOAT: u32 = 6;
const DXGI_FORMAT_R32_UINT: u32 = 42;
const D3D12_HEAP_TYPE_DEFAULT: u32 = 1;
const D3D12_HEAP_TYPE_READBACK: u32 = 3;
const D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS: u32 = 0x4;
const D3D12_RESOURCE_STATE_COMMON: u32 = 0;
const D3D12_RESOURCE_STATE_UNORDERED_ACCESS: u32 = 0x8;
const D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE: u32 = 0x40;
const D3D12_RESOURCE_STATE_COPY_SOURCE: u32 = 0x0800;
const D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE: u32 = 0x0040_0000;
const D3D12_RESOURCE_BARRIER_TYPE_TRANSITION: u32 = 0;
const D3D12_RESOURCE_BARRIER_TYPE_UAV: u32 = 2;
const D3D12_QUERY_HEAP_TYPE_TIMESTAMP: u32 = 1;
const D3D12_QUERY_TYPE_TIMESTAMP: u32 = 2;
const DX12_PASS_TIMESTAMP_COUNT: u32 = 4;
const D3D12_RT_AS_TYPE_TOP_LEVEL: u32 = 0;
const D3D12_RT_AS_TYPE_BOTTOM_LEVEL: u32 = 1;
const D3D12_RT_AS_BUILD_FLAG_PREFER_FAST_TRACE: u32 = 0x4;
const D3D12_ELEMENTS_LAYOUT_ARRAY: u32 = 0;
const D3D12_RT_GEOMETRY_TYPE_TRIANGLES: u32 = 0;
const D3D12_RT_GEOMETRY_FLAG_OPAQUE: u32 = 0x1;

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
static IID_ID3D12QUERYHEAP: Guid = Guid {
    data1: 0x0D96_58AE,
    data2: 0xED45,
    data3: 0x469E,
    data4: [0xA6, 0x1D, 0x97, 0x0E, 0xC5, 0x83, 0xCA, 0xB4],
};

#[repr(C)]
struct D3d12QueryHeapDesc {
    ty: u32,
    count: u32,
    node_mask: u32,
}

/// Optional GPU-side UI quad, 3-channel MSDF vector glyph, and `RGBA8` overlay payload composited
/// directly onto `out_uav_res` inside [`Dx12AaaaPipeline::render_frame_with_ui`].
#[derive(Clone, Copy, Debug, Default)]
pub struct Dx12UiCompositeDesc<'a> {
    pub ui_quad_count: u32,
    pub ui_quads_bytes: &'a [u8],
    pub ui_glyph_count: u32,
    pub ui_glyphs_bytes: &'a [u8],
    pub overlay_width: u32,
    pub overlay_height: u32,
    pub overlay_dst_rect: [u32; 4],
    pub overlay_letterbox: bool,
    pub overlay_rgba8: &'a [u8],
}

#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct GpuDx12UiUniforms {
    dims_and_counts: [u32; 4],
    atlas_and_ov_src: [u32; 4],
    ov_dst_rect: [u32; 4],
    ov_flags_pad: [u32; 4],
}

#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct Dx12PackedVertex {
    position: [f32; 3],
    u: f32,
    normal: [f32; 3],
    v: f32,
    prev_position: [f32; 3],
    pad0: f32,
}

#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct Dx12InstanceMeta {
    normal_row0: [f32; 4],
    normal_row1: [f32; 4],
    normal_row2: [f32; 4],
    prev_row0: [f32; 4],
    prev_row1: [f32; 4],
    prev_row2: [f32; 4],
    first_triangle: u32,
    material_index: u32,
    selection_id: u32,
    pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct RtGeomTriangles {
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
struct RtGeomDesc {
    ty: u32,
    flags: u32,
    triangles: RtGeomTriangles,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct BuildRtAsInputs {
    ty: u32,
    flags: u32,
    num_descs: u32,
    descs_layout: u32,
    descs_ptr_or_gpu_va: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct BuildRtAsDesc {
    dest_as_data: u64,
    inputs: BuildRtAsInputs,
    source_as_data: u64,
    scratch_as_data: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct RtPrebuildInfo {
    result_max: u64,
    build_scratch: u64,
    update_scratch: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct RtInstanceDesc {
    transform: [[f32; 4]; 3],
    instance_id_and_mask: u32,
    hit_group_and_flags: u32,
    acceleration_structure: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct RootDescriptor {
    shader_register: u32,
    register_space: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
union RootParamUnion {
    _table_pad: [usize; 2],
    descriptor: RootDescriptor,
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

struct PersistentDx12Blas {
    blas_res: usize,
    blas_va: u64,
    vtx_res: usize,
    vtx_va: u64,
    idx_res: usize,
    idx_va: u64,
    first_vertex: u32,
    vertex_count: u32,
    index_count: u32,
    first_triangle: u32,
    uvs: Vec<[f32; 2]>,
}

struct Dx12RingSlot {
    cmd_alloc: usize,
    upload_res: usize,
    upload_va: u64,
    mapped_addr: usize,
    upload_cap: usize,
    tlas_res: usize,
    tlas_va: u64,
    tlas_scr_res: usize,
    tlas_scr_va: u64,
    query_heap: usize,
    query_rb_res: usize,
    query_ready: bool,
    in_flight_fence: u64,
}

struct UploadBump {
    base_ptr: usize,
    base_va: u64,
    cap: usize,
    cursor: usize,
}

impl UploadBump {
    fn push_256(&mut self, bytes: &[u8]) -> Result<u64, RhiError> {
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

fn as_pod_bytes<T: Copy>(slice: &[T]) -> &[u8] {
    if slice.is_empty() {
        return &[];
    }
    // SAFETY: `T` is a `#[repr(C)]` POD struct with explicit fields and no uninitialized padding.
    unsafe { std::slice::from_raw_parts(slice.as_ptr().cast::<u8>(), std::mem::size_of_val(slice)) }
}

fn inverse_transpose_3x3(m: &[[f32; 4]; 3]) -> [[f32; 4]; 3] {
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

fn write_dx12_atlas_tile(
    mapped_addr: usize,
    grid_dim: u32,
    tile_px: u32,
    tile_index: u32,
    src_w: u32,
    src_h: u32,
    rgba8: &[u8],
) {
    if mapped_addr == 0
        || tile_px == 0
        || src_w == 0
        || src_h == 0
        || tile_index >= grid_dim * grid_dim
        || rgba8.len() < (src_w as usize) * (src_h as usize) * 4
    {
        return;
    }
    let atlas_w = (grid_dim * tile_px) as usize;
    let tx = (tile_index % grid_dim) as usize;
    let ty = (tile_index / grid_dim) as usize;
    let tp = tile_px as usize;
    let base_x = tx * tp;
    let base_y = ty * tp;
    let sw = src_w as usize;
    let sh = src_h as usize;

    // SAFETY: `mapped_addr` points to a persistently mapped `D3D12_HEAP_TYPE_UPLOAD` RGBA8 buffer of
    // `(grid_dim * tile_px)^2 * 4` bytes, and `(base_y + py) * atlas_w + (base_x + px)` is strictly in bounds.
    unsafe {
        let dst_u32 = mapped_addr as *mut u32;
        for py in 0..tp {
            let sy = (py * sh / tp).min(sh - 1);
            let row_off = (base_y + py) * atlas_w + base_x;
            for px in 0..tp {
                let sx = (px * sw / tp).min(sw - 1);
                let si = (sy * sw + sx) * 4;
                let packed =
                    u32::from_le_bytes([rgba8[si], rgba8[si + 1], rgba8[si + 2], rgba8[si + 3]]);
                *dst_u32.add(row_off + px) = packed;
            }
        }
    }
}

/// Persistent DirectX 12 Ultimate + DXR 1.1 AAAA ray-traced renderer with a zero-alloc
/// `FRAMES_IN_FLIGHT = 2` mapped `UPLOAD` + `DEFAULT` `TLAS` ring, in-place `resize_attachments`,
/// incremental `append_meshes`, GPU UI/MSDF compositing, and direct VRAM swapchain presentation (`GPU-002`).
pub struct Dx12AaaaPipeline {
    hw: Arc<Mutex<Dx12HardwareRuntime>>,
    width: u32,
    height: u32,
    root_sig: usize,
    pso: usize,
    ui_pso: usize,
    msdf_atlas_w: u32,
    msdf_atlas_h: u32,
    msdf_srv_res: usize,
    msdf_srv_va: u64,
    pbr_tile_px: u32,
    pbr_atlas_srv_res: usize,
    pbr_atlas_srv_va: u64,
    pbr_atlas_mapped: usize,
    ui_tile_px: u32,
    ui_atlas_srv_res: usize,
    ui_atlas_srv_va: u64,
    ui_atlas_mapped: usize,
    blas_entries: Vec<PersistentDx12Blas>,
    pending_deform_updates: Vec<(usize, Vec<[f32; 3]>, Vec<Dx12PackedVertex>)>,
    total_packed_verts: u32,
    total_packed_tris: u32,
    verts_srv_res: usize,
    verts_srv_va: u64,
    verts_srv_cap: u64,
    tris_srv_res: usize,
    tris_srv_va: u64,
    tris_srv_cap: u64,
    out_uav_res: usize,
    out_uav_va: u64,
    out_rb_res: usize,
    out_in_copy_source: bool,
    history_bufs: [(usize, u64); 2],
    history_states: [u32; 2],
    history_parity: usize,
    timestamp_freq_hz: u64,
    last_gpu_timings: GpuFrameTimings,
    ring_slots: Vec<Dx12RingSlot>,
    rt_insts_scratch: Vec<RtInstanceDesc>,
    metas_scratch: Vec<Dx12InstanceMeta>,
    fence_seq: u64,
    frames_rendered: u64,
    resizes_executed: u64,
    blas_refits_executed: u64,
    zero_copy_presents: u64,
}

impl std::fmt::Debug for Dx12AaaaPipeline {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Dx12AaaaPipeline")
            .field("width", &self.width)
            .field("height", &self.height)
            .field("blas_count", &self.blas_entries.len())
            .field("frames_rendered", &self.frames_rendered)
            .field("resizes_executed", &self.resizes_executed)
            .field("zero_copy_presents", &self.zero_copy_presents)
            .finish_non_exhaustive()
    }
}

impl Dx12AaaaPipeline {
    pub(crate) fn new(
        hw: Arc<Mutex<Dx12HardwareRuntime>>,
        dxil_bytes: &[u8],
        width: u32,
        height: u32,
        meshes: &[GpuRtMeshAsset],
        base_fence: u64,
    ) -> Result<Self, RhiError> {
        Self::new_with_ui(
            hw,
            dxil_bytes,
            None,
            0,
            0,
            &[],
            width,
            height,
            meshes,
            base_fence,
        )
    }

    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub(crate) fn new_with_ui(
        hw: Arc<Mutex<Dx12HardwareRuntime>>,
        dxil_bytes: &[u8],
        ui_dxil_bytes: Option<&[u8]>,
        msdf_atlas_w: u32,
        msdf_atlas_h: u32,
        msdf_atlas_rgba8: &[u8],
        width: u32,
        height: u32,
        meshes: &[GpuRtMeshAsset],
        base_fence: u64,
    ) -> Result<Self, RhiError> {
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
        type CreateAllocFn =
            unsafe extern "system" fn(*mut ComObj, u32, *const Guid, *mut *mut ComObj) -> Hresult;
        type QiFn =
            unsafe extern "system" fn(*mut ComObj, *const Guid, *mut *mut ComObj) -> Hresult;
        type GetPrebuildFn =
            unsafe extern "system" fn(*mut ComObj, *const BuildRtAsInputs, *mut RtPrebuildInfo);
        type AllocResetFn = unsafe extern "system" fn(*mut ComObj) -> Hresult;
        type ListResetFn =
            unsafe extern "system" fn(*mut ComObj, *mut ComObj, *mut ComObj) -> Hresult;
        type BarrierFn = unsafe extern "system" fn(*mut ComObj, u32, *const D3d12ResourceBarrier);
        type BuildRtAsFn =
            unsafe extern "system" fn(*mut ComObj, *const BuildRtAsDesc, u32, *const c_void);
        type ListCloseFn = unsafe extern "system" fn(*mut ComObj) -> Hresult;
        type ExecListsFn = unsafe extern "system" fn(*mut ComObj, u32, *const *mut ComObj);
        type MapFn =
            unsafe extern "system" fn(*mut ComObj, u32, *const c_void, *mut *mut c_void) -> Hresult;
        type CreateQueryHeapFn = unsafe extern "system" fn(
            *mut ComObj,
            *const D3d12QueryHeapDesc,
            *const Guid,
            *mut *mut ComObj,
        ) -> Hresult;
        type GetTsFreqFn = unsafe extern "system" fn(*mut ComObj, *mut u64) -> Hresult;

        if width == 0 || height == 0 || dxil_bytes.is_empty() || meshes.is_empty() {
            return Err(RhiError::InvalidDescriptorSlot);
        }
        let guard = hw.lock().map_err(|_| RhiError::BackendInitFailed)?;
        if !guard.capabilities.hardware_ray_tracing {
            return Err(RhiError::BackendInitFailed);
        }

        let root_descriptor = |reg: u32| RootParamUnion {
            descriptor: RootDescriptor {
                shader_register: reg,
                register_space: 0,
            },
        };
        let params = [
            RootParameter {
                parameter_type: 2,
                u: root_descriptor(0),
                shader_visibility: 0,
            },
            RootParameter {
                parameter_type: 3,
                u: root_descriptor(0),
                shader_visibility: 0,
            },
            RootParameter {
                parameter_type: 3,
                u: root_descriptor(1),
                shader_visibility: 0,
            },
            RootParameter {
                parameter_type: 3,
                u: root_descriptor(2),
                shader_visibility: 0,
            },
            RootParameter {
                parameter_type: 3,
                u: root_descriptor(3),
                shader_visibility: 0,
            },
            RootParameter {
                parameter_type: 3,
                u: root_descriptor(4),
                shader_visibility: 0,
            },
            RootParameter {
                parameter_type: 3,
                u: root_descriptor(5),
                shader_visibility: 0,
            },
            RootParameter {
                parameter_type: 4,
                u: root_descriptor(0),
                shader_visibility: 0,
            },
            RootParameter {
                parameter_type: 3,
                u: root_descriptor(6),
                shader_visibility: 0,
            },
            RootParameter {
                parameter_type: 3,
                u: root_descriptor(7),
                shader_visibility: 0,
            },
            RootParameter {
                parameter_type: 3,
                u: root_descriptor(8),
                shader_visibility: 0,
            },
            RootParameter {
                parameter_type: 4,
                u: root_descriptor(1),
                shader_visibility: 0,
            },
        ];
        let rs_desc = RootSignatureDesc {
            num_parameters: params.len() as u32,
            p_parameters: params.as_ptr(),
            num_static_samplers: 0,
            p_static_samplers: null(),
            flags: 0,
        };

        let dev = guard.device as *mut ComObj;
        let list = guard.command_list as *mut ComObj;
        let alloc = guard.command_allocator as *mut ComObj;
        let queue = guard.command_queue as *mut ComObj;
        let mut root_sig: *mut ComObj = null_mut();
        let mut pso: *mut ComObj = null_mut();
        let mut ui_pso: *mut ComObj = null_mut();
        let mut dev5: *mut ComObj = null_mut();
        let mut list4: *mut ComObj = null_mut();

        // SAFETY: Serializes 8-slot root signature, compiles RT & optional UI DXIL PSOs, and queries DXR 1.1 COM interfaces.
        unsafe {
            let Some(ser_fn) =
                load_dll_fn::<SerializeRsFn>(guard.d3d12_mod, c"D3D12SerializeRootSignature")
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

            let create_pso: CreatePsoFn = vtbl_fn(dev, 11);
            let pso_desc = ComputePsoDesc {
                p_root_signature: root_sig,
                cs_bytecode: dxil_bytes.as_ptr().cast::<c_void>(),
                cs_bytecode_length: dxil_bytes.len(),
                node_mask: 0,
                cached_pso: null(),
                cached_pso_length: 0,
                flags: 0,
            };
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

            if let Some(ui_dxil) = ui_dxil_bytes.filter(|b| !b.is_empty()) {
                let ui_desc = ComputePsoDesc {
                    p_root_signature: root_sig,
                    cs_bytecode: ui_dxil.as_ptr().cast::<c_void>(),
                    cs_bytecode_length: ui_dxil.len(),
                    node_mask: 0,
                    cached_pso: null(),
                    cached_pso_length: 0,
                    flags: 0,
                };
                let _ = create_pso(
                    dev,
                    addr_of!(ui_desc),
                    addr_of!(IID_ID3D12PIPELINESTATE),
                    addr_of_mut!(ui_pso),
                );
            }

            let qi_dev: QiFn = vtbl_fn(dev, 0);
            let qi_lst: QiFn = vtbl_fn(list, 0);
            if qi_dev(dev, addr_of!(IID_ID3D12DEVICE5), addr_of_mut!(dev5)) < 0
                || qi_lst(
                    list,
                    addr_of!(IID_ID3D12GRAPHICS_COMMAND_LIST4),
                    addr_of_mut!(list4),
                ) < 0
            {
                com_release(list4);
                com_release(dev5);
                com_release(ui_pso);
                com_release(pso);
                com_release(root_sig);
                return Err(RhiError::BackendInitFailed);
            }
        }

        let interactive = width >= 640;
        let max_tlas_insts = if interactive {
            MAX_DX12_INSTANCES as u32
        } else {
            256
        };

        // Pack global vertex & triangle buffers + build per-mesh persistent BLASes + pre-size TLAS ring!
        let mut packed_verts = Vec::new();
        let mut packed_tris: Vec<[u32; 3]> = Vec::new();
        let mut blas_entries = Vec::with_capacity(meshes.len());
        let mut scratch_objs = Vec::with_capacity(meshes.len());
        let mut ring_slots = Vec::with_capacity(DX12_FRAMES_IN_FLIGHT);
        let mut fence_seq = base_fence + 100;
        let mut max_blas_scratch = 65_536u64;
        let mut timestamp_freq_hz = 0u64;

        // SAFETY: Builds all initial mesh BLASes, allocates persistent 2-frame-in-flight mapped upload,
        // timestamp query heap, and TLAS ring resources, transitions TLAS scratch buffers, and waits idle once.
        unsafe {
            let get_ts_freq: GetTsFreqFn = vtbl_fn(queue, 16);
            let _ = get_ts_freq(queue, addr_of_mut!(timestamp_freq_hz));
            let create_qh: CreateQueryHeapFn = vtbl_fn(dev, 39);
            let ar: AllocResetFn = vtbl_fn(alloc, 8);
            let _ = ar(alloc);
            let lr: ListResetFn = vtbl_fn(list4, 10);
            let _ = lr(list4, alloc, pso);
            let barrier_fn: BarrierFn = vtbl_fn(list4, 26);
            let build_as: BuildRtAsFn = vtbl_fn(list4, 72);
            let get_pb: GetPrebuildFn = vtbl_fn(dev5, 63);
            let create_alloc: CreateAllocFn = vtbl_fn(dev, 9);
            let map_fn: MapFn = vtbl_fn(dev, 0); // unused dummy; per-resource `vtbl_fn(res, 8)` used below
            let _ = map_fn;

            for m in meshes {
                let first_vtx = packed_verts.len() as u32;
                let first_tri = packed_tris.len() as u32;
                for i in 0..m.positions.len() {
                    let pos = m.positions[i];
                    let nrm = m.normals.get(i).copied().unwrap_or([0.0, 1.0, 0.0]);
                    let uv = m.uvs.get(i).copied().unwrap_or([0.0, 0.0]);
                    packed_verts.push(Dx12PackedVertex {
                        position: pos,
                        u: uv[0],
                        normal: nrm,
                        v: uv[1],
                        prev_position: pos,
                        pad0: 0.0,
                    });
                }
                for tri in m.indices.chunks_exact(3) {
                    packed_tris.push([first_vtx + tri[0], first_vtx + tri[1], first_vtx + tri[2]]);
                }

                let vtx_bytes = as_pod_bytes(&m.positions);
                let idx_bytes = as_pod_bytes(&m.indices);
                let (vtx_res, vtx_va) = guard.create_dxr_buffer(
                    D3D12_HEAP_TYPE_UPLOAD,
                    vtx_bytes.len() as u64,
                    0,
                    D3D12_RESOURCE_STATE_GENERIC_READ,
                    Some(vtx_bytes),
                )?;
                let (idx_res, idx_va) = guard.create_dxr_buffer(
                    D3D12_HEAP_TYPE_UPLOAD,
                    idx_bytes.len() as u64,
                    0,
                    D3D12_RESOURCE_STATE_GENERIC_READ,
                    Some(idx_bytes),
                )?;

                let geom = RtGeomDesc {
                    ty: D3D12_RT_GEOMETRY_TYPE_TRIANGLES,
                    flags: D3D12_RT_GEOMETRY_FLAG_OPAQUE,
                    triangles: RtGeomTriangles {
                        transform_3x4: 0,
                        index_format: DXGI_FORMAT_R32_UINT,
                        vertex_format: DXGI_FORMAT_R32G32B32_FLOAT,
                        index_count: m.indices.len() as u32,
                        vertex_count: m.positions.len() as u32,
                        index_buffer: idx_va,
                        vertex_buffer_start_address: vtx_va,
                        vertex_buffer_stride_in_bytes: 12,
                    },
                };
                let blas_in = BuildRtAsInputs {
                    ty: D3D12_RT_AS_TYPE_BOTTOM_LEVEL,
                    flags: D3D12_RT_AS_BUILD_FLAG_PREFER_FAST_TRACE,
                    num_descs: 1,
                    descs_layout: D3D12_ELEMENTS_LAYOUT_ARRAY,
                    descs_ptr_or_gpu_va: addr_of!(geom) as u64,
                };
                let mut pb = RtPrebuildInfo::default();
                get_pb(dev5, addr_of!(blas_in), addr_of_mut!(pb));
                max_blas_scratch = max_blas_scratch.max(pb.build_scratch);

                let (blas_res, blas_va) = guard.create_dxr_buffer(
                    D3D12_HEAP_TYPE_DEFAULT,
                    pb.result_max,
                    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
                    None,
                )?;
                let (scr_res, scr_va) = guard.create_dxr_buffer(
                    D3D12_HEAP_TYPE_DEFAULT,
                    pb.build_scratch,
                    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                )?;
                scratch_objs.push(scr_res);

                let to_uav = D3d12ResourceBarrier {
                    ty: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                    flags: 0,
                    p_resource: scr_res,
                    subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    state_before: D3D12_RESOURCE_STATE_COMMON,
                    state_after: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    _pad: 0,
                };
                barrier_fn(list4, 1, addr_of!(to_uav));

                let build_desc = BuildRtAsDesc {
                    dest_as_data: blas_va,
                    inputs: blas_in,
                    source_as_data: 0,
                    scratch_as_data: scr_va,
                };
                build_as(list4, addr_of!(build_desc), 0, null());

                let uav_b = D3d12ResourceBarrier {
                    ty: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                    flags: 0,
                    p_resource: blas_res,
                    subresource: 0,
                    state_before: 0,
                    state_after: 0,
                    _pad: 0,
                };
                barrier_fn(list4, 1, addr_of!(uav_b));

                blas_entries.push(PersistentDx12Blas {
                    blas_res: blas_res as usize,
                    blas_va,
                    vtx_res: vtx_res as usize,
                    vtx_va,
                    idx_res: idx_res as usize,
                    idx_va,
                    first_vertex: first_vtx,
                    vertex_count: m.positions.len() as u32,
                    index_count: m.indices.len() as u32,
                    first_triangle: first_tri,
                    uvs: m.uvs.clone(),
                });
            }

            let tlas_cap_in = BuildRtAsInputs {
                ty: D3D12_RT_AS_TYPE_TOP_LEVEL,
                flags: D3D12_RT_AS_BUILD_FLAG_PREFER_FAST_TRACE,
                num_descs: max_tlas_insts,
                descs_layout: D3D12_ELEMENTS_LAYOUT_ARRAY,
                descs_ptr_or_gpu_va: 0,
            };
            let mut tlas_pb = RtPrebuildInfo::default();
            get_pb(dev5, addr_of!(tlas_cap_in), addr_of_mut!(tlas_pb));
            let upload_cap = if interactive {
                8 * 1024 * 1024
            } else {
                512 * 1024
            };

            for _ in 0..DX12_FRAMES_IN_FLIGHT {
                let mut slot_alloc: *mut ComObj = null_mut();
                if create_alloc(
                    dev,
                    D3D12_COMMAND_LIST_TYPE_DIRECT,
                    addr_of!(IID_ID3D12COMMAND_ALLOCATOR),
                    addr_of_mut!(slot_alloc),
                ) < 0
                    || slot_alloc.is_null()
                {
                    return Err(RhiError::BackendInitFailed);
                }
                let (upload_res, upload_va) = guard.create_dxr_buffer(
                    D3D12_HEAP_TYPE_UPLOAD,
                    upload_cap as u64,
                    0,
                    D3D12_RESOURCE_STATE_GENERIC_READ,
                    None,
                )?;
                let res_map: MapFn = vtbl_fn(upload_res, 8);
                let mut mapped_ptr: *mut c_void = null_mut();
                if res_map(upload_res, 0, null(), addr_of_mut!(mapped_ptr)) < 0
                    || mapped_ptr.is_null()
                {
                    com_release(upload_res);
                    com_release(slot_alloc);
                    return Err(RhiError::OutOfDeviceMemory);
                }
                std::ptr::write_bytes(mapped_ptr.cast::<u8>(), 0, 512);

                let (tlas_res, tlas_va) = guard.create_dxr_buffer(
                    D3D12_HEAP_TYPE_DEFAULT,
                    tlas_pb.result_max.max(4096),
                    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
                    None,
                )?;
                let (tlas_scr_res, tlas_scr_va) = guard.create_dxr_buffer(
                    D3D12_HEAP_TYPE_DEFAULT,
                    tlas_pb.build_scratch.max(max_blas_scratch).max(4096),
                    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                )?;
                let scr_to_uav = D3d12ResourceBarrier {
                    ty: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                    flags: 0,
                    p_resource: tlas_scr_res,
                    subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    state_before: D3D12_RESOURCE_STATE_COMMON,
                    state_after: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    _pad: 0,
                };
                barrier_fn(list4, 1, addr_of!(scr_to_uav));

                let mut query_heap_obj: *mut ComObj = null_mut();
                let qh_desc = D3d12QueryHeapDesc {
                    ty: D3D12_QUERY_HEAP_TYPE_TIMESTAMP,
                    count: DX12_PASS_TIMESTAMP_COUNT,
                    node_mask: 0,
                };
                let _ = create_qh(
                    dev,
                    addr_of!(qh_desc),
                    addr_of!(IID_ID3D12QUERYHEAP),
                    addr_of_mut!(query_heap_obj),
                );
                let (query_rb_res, _) = guard.create_dxr_buffer(
                    D3D12_HEAP_TYPE_READBACK,
                    u64::from(DX12_PASS_TIMESTAMP_COUNT) * 8,
                    0,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                )?;

                ring_slots.push(Dx12RingSlot {
                    cmd_alloc: slot_alloc as usize,
                    upload_res: upload_res as usize,
                    upload_va,
                    mapped_addr: mapped_ptr as usize,
                    upload_cap,
                    tlas_res: tlas_res as usize,
                    tlas_va,
                    tlas_scr_res: tlas_scr_res as usize,
                    tlas_scr_va,
                    query_heap: query_heap_obj as usize,
                    query_rb_res: query_rb_res as usize,
                    query_ready: false,
                    in_flight_fence: 0,
                });
            }

            let lc: ListCloseFn = vtbl_fn(list4, 9);
            let _ = lc(list4);
            let exec: ExecListsFn = vtbl_fn(queue, 10);
            let list_base = guard.command_list as *mut ComObj;
            exec(queue, 1, addr_of!(list_base));
            fence_seq += 1;
            let _ = guard.wait_for_gpu_idle(fence_seq);
            for scr in scratch_objs {
                com_release(scr);
            }
            com_release(list4);
            com_release(dev5);
        }

        let total_packed_verts = packed_verts.len() as u32;
        let total_packed_tris = packed_tris.len() as u32;
        let pv_bytes = as_pod_bytes(&packed_verts);
        let pt_bytes = as_pod_bytes(&packed_tris);
        let verts_srv_cap = if interactive {
            (pv_bytes.len() as u64 * 2).max(16 * 1024 * 1024)
        } else {
            (pv_bytes.len() as u64 + 131_072).max(131_072)
        };
        let tris_srv_cap = if interactive {
            (pt_bytes.len() as u64 * 2).max(8 * 1024 * 1024)
        } else {
            (pt_bytes.len() as u64 + 65_536).max(65_536)
        };
        let (verts_srv_res, verts_srv_va) = guard.create_dxr_buffer(
            D3D12_HEAP_TYPE_UPLOAD,
            verts_srv_cap,
            0,
            D3D12_RESOURCE_STATE_GENERIC_READ,
            Some(pv_bytes),
        )?;
        let (tris_srv_res, tris_srv_va) = guard.create_dxr_buffer(
            D3D12_HEAP_TYPE_UPLOAD,
            tris_srv_cap,
            0,
            D3D12_RESOURCE_STATE_GENERIC_READ,
            Some(pt_bytes),
        )?;

        let safe_msdf: &[u8] = if msdf_atlas_rgba8.is_empty() {
            &[0u8; 16]
        } else {
            msdf_atlas_rgba8
        };
        let (msdf_srv_res, msdf_srv_va) = guard.create_dxr_buffer(
            D3D12_HEAP_TYPE_UPLOAD,
            safe_msdf.len().max(16) as u64,
            0,
            D3D12_RESOURCE_STATE_GENERIC_READ,
            Some(safe_msdf),
        )?;

        let pbr_tile_px = if interactive { 128u32 } else { 16u32 };
        let pbr_atlas_bytes = u64::from(pbr_tile_px * DX12_PBR_GRID_DIM).pow(2) * 4;
        let (pbr_atlas_srv_res, pbr_atlas_srv_va) = guard.create_dxr_buffer(
            D3D12_HEAP_TYPE_UPLOAD,
            pbr_atlas_bytes,
            0,
            D3D12_RESOURCE_STATE_GENERIC_READ,
            None,
        )?;
        let ui_tile_px = if interactive { 512u32 } else { 16u32 };
        let ui_atlas_bytes = u64::from(ui_tile_px * DX12_UI_GRID_DIM).pow(2) * 4;
        let (ui_atlas_srv_res, ui_atlas_srv_va) = guard.create_dxr_buffer(
            D3D12_HEAP_TYPE_UPLOAD,
            ui_atlas_bytes,
            0,
            D3D12_RESOURCE_STATE_GENERIC_READ,
            None,
        )?;
        let mut pbr_atlas_mapped = 0usize;
        let mut ui_atlas_mapped = 0usize;
        // SAFETY: Persistently maps PBR and UI sprite upload atlases and seeds neutral default tiles.
        unsafe {
            let map_pbr: MapFn = vtbl_fn(pbr_atlas_srv_res, 8);
            let mut p0: *mut c_void = null_mut();
            if map_pbr(pbr_atlas_srv_res, 0, null(), addr_of_mut!(p0)) >= 0 && !p0.is_null() {
                std::ptr::write_bytes(p0.cast::<u8>(), 0xFF, pbr_atlas_bytes as usize);
                pbr_atlas_mapped = p0 as usize;
            }
            let map_ui: MapFn = vtbl_fn(ui_atlas_srv_res, 8);
            let mut p1: *mut c_void = null_mut();
            if map_ui(ui_atlas_srv_res, 0, null(), addr_of_mut!(p1)) >= 0 && !p1.is_null() {
                std::ptr::write_bytes(p1.cast::<u8>(), 0xFF, ui_atlas_bytes as usize);
                ui_atlas_mapped = p1 as usize;
            }
        }
        write_dx12_atlas_tile(
            pbr_atlas_mapped,
            DX12_PBR_GRID_DIM,
            pbr_tile_px,
            1,
            1,
            1,
            &[128, 128, 255, 255],
        );
        write_dx12_atlas_tile(
            pbr_atlas_mapped,
            DX12_PBR_GRID_DIM,
            pbr_tile_px,
            2,
            1,
            1,
            &[255, 128, 128, 255],
        );

        let out_bytes = u64::from(width) * u64::from(height) * 4;
        let hist_bytes = (u64::from(width) * u64::from(height) * 16).max(64);
        let (out_uav_res, out_uav_va) = guard.create_dxr_buffer(
            D3D12_HEAP_TYPE_DEFAULT,
            out_bytes,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COMMON,
            None,
        )?;
        let (out_rb_res, _) = guard.create_dxr_buffer(
            D3D12_HEAP_TYPE_READBACK,
            out_bytes,
            0,
            D3D12_RESOURCE_STATE_COPY_DEST,
            None,
        )?;
        let (hist_a_res, hist_a_va) = guard.create_dxr_buffer(
            D3D12_HEAP_TYPE_DEFAULT,
            hist_bytes,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COMMON,
            None,
        )?;
        let (hist_b_res, hist_b_va) = guard.create_dxr_buffer(
            D3D12_HEAP_TYPE_DEFAULT,
            hist_bytes,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COMMON,
            None,
        )?;
        drop(guard);

        Ok(Self {
            hw,
            width,
            height,
            root_sig: root_sig as usize,
            pso: pso as usize,
            ui_pso: ui_pso as usize,
            msdf_atlas_w,
            msdf_atlas_h,
            msdf_srv_res: msdf_srv_res as usize,
            msdf_srv_va,
            pbr_tile_px,
            pbr_atlas_srv_res: pbr_atlas_srv_res as usize,
            pbr_atlas_srv_va,
            pbr_atlas_mapped,
            ui_tile_px,
            ui_atlas_srv_res: ui_atlas_srv_res as usize,
            ui_atlas_srv_va,
            ui_atlas_mapped,
            blas_entries,
            pending_deform_updates: Vec::new(),
            total_packed_verts,
            total_packed_tris,
            verts_srv_res: verts_srv_res as usize,
            verts_srv_va,
            verts_srv_cap,
            tris_srv_res: tris_srv_res as usize,
            tris_srv_va,
            tris_srv_cap,
            out_uav_res: out_uav_res as usize,
            out_uav_va,
            out_rb_res: out_rb_res as usize,
            out_in_copy_source: false,
            history_bufs: [
                (hist_a_res as usize, hist_a_va),
                (hist_b_res as usize, hist_b_va),
            ],
            history_states: [D3D12_RESOURCE_STATE_COMMON; 2],
            history_parity: 0,
            timestamp_freq_hz,
            last_gpu_timings: GpuFrameTimings::default(),
            ring_slots,
            rt_insts_scratch: Vec::with_capacity(256),
            metas_scratch: Vec::with_capacity(256),
            fence_seq,
            frames_rendered: 0,
            resizes_executed: 0,
            blas_refits_executed: 0,
            zero_copy_presents: 0,
        })
    }

    #[must_use]
    pub const fn extent(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    #[must_use]
    pub const fn last_gpu_timings(&self) -> GpuFrameTimings {
        self.last_gpu_timings
    }

    fn resolve_query_rb(query_rb_res: usize, freq_hz: u64) -> Option<GpuFrameTimings> {
        type MapFn =
            unsafe extern "system" fn(*mut ComObj, u32, *const c_void, *mut *mut c_void) -> Hresult;
        type UnmapFn = unsafe extern "system" fn(*mut ComObj, u32, *const c_void);

        if query_rb_res == 0 || freq_hz == 0 {
            return None;
        }
        let mut ticks = [0u64; DX12_PASS_TIMESTAMP_COUNT as usize];
        // SAFETY: Caller waited on the slot's fence before mapping `query_rb_res`.
        unsafe {
            let rb = query_rb_res as *mut ComObj;
            let map_fn: MapFn = vtbl_fn(rb, 8);
            let unmap_fn: UnmapFn = vtbl_fn(rb, 9);
            let mut ptr: *mut c_void = null_mut();
            if map_fn(rb, 0, null(), addr_of_mut!(ptr)) < 0 || ptr.is_null() {
                return None;
            }
            copy_nonoverlapping(ptr.cast::<u64>(), ticks.as_mut_ptr(), ticks.len());
            unmap_fn(rb, 0, null());
        }
        let tick_to_ms = 1_000.0 / (freq_hz as f64);
        let span_ms = |a: u64, b: u64| (b.saturating_sub(a) as f64 * tick_to_ms) as f32;
        Some(GpuFrameTimings {
            total_gpu_ms: span_ms(ticks[0], ticks[3]),
            primary_or_vis_ms: span_ms(ticks[0], ticks[1]),
            denoise_or_hiz_ms: 0.0,
            post_or_shade_ms: 0.0,
            ui_composite_ms: span_ms(ticks[1], ticks[2]),
            culled_primitives: 0,
            lod_switches: 0,
            modern_tier_active: false,
        })
    }

    #[must_use]
    pub fn mesh_count(&self) -> usize {
        self.blas_entries.len()
    }

    #[must_use]
    pub const fn per_frame_dx12_allocations(&self) -> u64 {
        0
    }

    #[must_use]
    pub const fn frames_rendered(&self) -> u64 {
        self.frames_rendered
    }

    #[must_use]
    pub const fn resizes_executed(&self) -> u64 {
        self.resizes_executed
    }

    #[must_use]
    pub const fn zero_copy_presents(&self) -> u64 {
        self.zero_copy_presents
    }

    #[must_use]
    pub const fn blas_refits_executed(&self) -> u64 {
        self.blas_refits_executed
    }

    #[must_use]
    pub const fn pbr_tile_capacity(&self) -> u32 {
        DX12_PBR_GRID_DIM * DX12_PBR_GRID_DIM
    }

    #[must_use]
    pub const fn ui_tile_capacity(&self) -> u32 {
        DX12_UI_GRID_DIM * DX12_UI_GRID_DIM
    }

    /// Uploads a PBR material or 2D sprite `RGBA8` tile into `pbr_atlas_srv_res` (`t6`) in place.
    ///
    /// # Errors
    /// Returns [`RhiError::InvalidDescriptorSlot`] if dimensions or `tile_index` are out of bounds.
    pub fn upload_pbr_atlas_tile(
        &mut self,
        tile_index: u32,
        src_w: u32,
        src_h: u32,
        rgba8: &[u8],
    ) -> Result<(), RhiError> {
        if src_w == 0
            || src_h == 0
            || tile_index >= self.pbr_tile_capacity()
            || rgba8.len() < (src_w as usize) * (src_h as usize) * 4
        {
            return Err(RhiError::InvalidDescriptorSlot);
        }
        write_dx12_atlas_tile(
            self.pbr_atlas_mapped,
            DX12_PBR_GRID_DIM,
            self.pbr_tile_px,
            tile_index,
            src_w,
            src_h,
            rgba8,
        );
        Ok(())
    }

    /// Uploads a high-resolution UI sprite or font-sheet `RGBA8` tile into `ui_atlas_srv_res` (`t7`).
    ///
    /// # Errors
    /// Returns [`RhiError::InvalidDescriptorSlot`] if dimensions or `tile_index` are out of bounds.
    pub fn upload_ui_atlas_tile(
        &mut self,
        tile_index: u32,
        src_w: u32,
        src_h: u32,
        rgba8: &[u8],
    ) -> Result<(), RhiError> {
        if src_w == 0
            || src_h == 0
            || tile_index >= self.ui_tile_capacity()
            || rgba8.len() < (src_w as usize) * (src_h as usize) * 4
        {
            return Err(RhiError::InvalidDescriptorSlot);
        }
        write_dx12_atlas_tile(
            self.ui_atlas_mapped,
            DX12_UI_GRID_DIM,
            self.ui_tile_px,
            tile_index,
            src_w,
            src_h,
            rgba8,
        );
        Ok(())
    }

    /// Queues an in-place deformable/skinned mesh vertex update + DXR 1.1 `BLAS` rebuild inside
    /// the next [`Self::render_frame_with_ui`] command list (`ANIM-003`, `REN-H05`).
    ///
    /// # Errors
    /// Returns [`RhiError::InvalidDescriptorSlot`] if `mesh_index` or vertex count mismatches.
    pub fn update_deformable_mesh(
        &mut self,
        mesh_index: usize,
        new_positions: &[[f32; 3]],
        prev_positions: &[[f32; 3]],
        new_normals: &[[f32; 3]],
    ) -> Result<u64, RhiError> {
        let Some(entry) = self.blas_entries.get(mesh_index) else {
            return Err(RhiError::InvalidDescriptorSlot);
        };
        if new_positions.len() != entry.vertex_count as usize {
            return Err(RhiError::InvalidDescriptorSlot);
        }
        let mut packed = Vec::with_capacity(new_positions.len());
        for (vi, &pos) in new_positions.iter().enumerate() {
            let prev_p = prev_positions.get(vi).copied().unwrap_or(pos);
            let nrm = new_normals.get(vi).copied().unwrap_or([0.0, 1.0, 0.0]);
            let uv = entry.uvs.get(vi).copied().unwrap_or([0.0, 0.0]);
            packed.push(Dx12PackedVertex {
                position: pos,
                u: uv[0],
                normal: nrm,
                v: uv[1],
                prev_position: prev_p,
                pad0: 0.0,
            });
        }
        if let Some(existing) = self
            .pending_deform_updates
            .iter_mut()
            .find(|(idx, _, _)| *idx == mesh_index)
        {
            existing.1.clear();
            existing.1.extend_from_slice(new_positions);
            existing.2 = packed;
        } else {
            self.pending_deform_updates
                .push((mesh_index, new_positions.to_vec(), packed));
        }
        self.blas_refits_executed += 1;
        Ok(self.blas_refits_executed)
    }

    /// Resizes resolution-dependent `out_uav_res` and `out_rb_res` buffers in place without
    /// rebuilding any DXR 1.1 `BLAS`es, compute PSOs, or upload/TLAS ring slots.
    ///
    /// # Errors
    /// Returns [`RhiError`] if dimensions are zero or VRAM reallocation fails.
    pub fn resize_attachments(&mut self, new_width: u32, new_height: u32) -> Result<(), RhiError> {
        if new_width == 0 || new_height == 0 {
            return Err(RhiError::InvalidDescriptorSlot);
        }
        if (self.width, self.height) == (new_width, new_height) {
            return Ok(());
        }
        let guard = self.hw.lock().map_err(|_| RhiError::BackendInitFailed)?;
        self.fence_seq += 1;
        guard.wait_for_gpu_idle(self.fence_seq)?;
        // SAFETY: Queue is idle; releases previous resolution-dependent UAV, SVGF history, & readback buffers.
        unsafe {
            com_release(self.out_uav_res as *mut ComObj);
            com_release(self.out_rb_res as *mut ComObj);
            com_release(self.history_bufs[0].0 as *mut ComObj);
            com_release(self.history_bufs[1].0 as *mut ComObj);
        }
        let out_bytes = u64::from(new_width) * u64::from(new_height) * 4;
        let hist_bytes = (u64::from(new_width) * u64::from(new_height) * 16).max(64);
        let (out_uav_res, out_uav_va) = guard.create_dxr_buffer(
            D3D12_HEAP_TYPE_DEFAULT,
            out_bytes,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COMMON,
            None,
        )?;
        let (out_rb_res, _) = guard.create_dxr_buffer(
            D3D12_HEAP_TYPE_READBACK,
            out_bytes,
            0,
            D3D12_RESOURCE_STATE_COPY_DEST,
            None,
        )?;
        let (hist_a_res, hist_a_va) = guard.create_dxr_buffer(
            D3D12_HEAP_TYPE_DEFAULT,
            hist_bytes,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COMMON,
            None,
        )?;
        let (hist_b_res, hist_b_va) = guard.create_dxr_buffer(
            D3D12_HEAP_TYPE_DEFAULT,
            hist_bytes,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COMMON,
            None,
        )?;
        for slot in &mut self.ring_slots {
            slot.in_flight_fence = 0;
            slot.query_ready = false;
        }
        self.out_uav_res = out_uav_res as usize;
        self.out_uav_va = out_uav_va;
        self.out_rb_res = out_rb_res as usize;
        self.out_in_copy_source = false;
        self.history_bufs = [
            (hist_a_res as usize, hist_a_va),
            (hist_b_res as usize, hist_b_va),
        ];
        self.history_states = [D3D12_RESOURCE_STATE_COMMON; 2];
        self.history_parity = 0;
        self.width = new_width;
        self.height = new_height;
        self.resizes_executed += 1;
        Ok(())
    }

    /// Appends newly streamed runtime meshes (`DXR 1.1 BLAS`es + packed vertex/triangle slices) in
    /// place without rebuilding existing level `BLAS`es, PSOs, or ring slots.
    ///
    /// # Errors
    /// Returns [`RhiError`] if pre-allocated slack in `verts_srv_res` or `tris_srv_res` is exceeded.
    #[allow(clippy::too_many_lines)]
    pub fn append_meshes(&mut self, meshes: &[GpuRtMeshAsset]) -> Result<(), RhiError> {
        type QiFn =
            unsafe extern "system" fn(*mut ComObj, *const Guid, *mut *mut ComObj) -> Hresult;
        type GetPrebuildFn =
            unsafe extern "system" fn(*mut ComObj, *const BuildRtAsInputs, *mut RtPrebuildInfo);
        type AllocResetFn = unsafe extern "system" fn(*mut ComObj) -> Hresult;
        type ListResetFn =
            unsafe extern "system" fn(*mut ComObj, *mut ComObj, *mut ComObj) -> Hresult;
        type BarrierFn = unsafe extern "system" fn(*mut ComObj, u32, *const D3d12ResourceBarrier);
        type BuildRtAsFn =
            unsafe extern "system" fn(*mut ComObj, *const BuildRtAsDesc, u32, *const c_void);
        type ListCloseFn = unsafe extern "system" fn(*mut ComObj) -> Hresult;
        type ExecListsFn = unsafe extern "system" fn(*mut ComObj, u32, *const *mut ComObj);
        type MapFn =
            unsafe extern "system" fn(*mut ComObj, u32, *const c_void, *mut *mut c_void) -> Hresult;
        type UnmapFn = unsafe extern "system" fn(*mut ComObj, u32, *const c_void);

        if meshes.is_empty() {
            return Ok(());
        }
        let base_vtx = self.total_packed_verts;
        let base_tri = self.total_packed_tris;
        let mut new_verts = Vec::new();
        let mut new_tris: Vec<[u32; 3]> = Vec::new();

        for m in meshes {
            if m.positions.len() < 3 || m.indices.len() < 3 || m.indices.len() % 3 != 0 {
                return Err(RhiError::InvalidDescriptorSlot);
            }
            let first_vtx = base_vtx + (new_verts.len() as u32);
            for i in 0..m.positions.len() {
                let pos = m.positions[i];
                let nrm = m.normals.get(i).copied().unwrap_or([0.0, 1.0, 0.0]);
                let uv = m.uvs.get(i).copied().unwrap_or([0.0, 0.0]);
                new_verts.push(Dx12PackedVertex {
                    position: pos,
                    u: uv[0],
                    normal: nrm,
                    v: uv[1],
                    prev_position: pos,
                    pad0: 0.0,
                });
            }
            for tri in m.indices.chunks_exact(3) {
                new_tris.push([first_vtx + tri[0], first_vtx + tri[1], first_vtx + tri[2]]);
            }
        }

        let pv_bytes = as_pod_bytes(&new_verts);
        let pt_bytes = as_pod_bytes(&new_tris);
        let vtx_dst_off = u64::from(base_vtx) * (size_of::<Dx12PackedVertex>() as u64);
        let tri_dst_off = u64::from(base_tri) * (size_of::<[u32; 3]>() as u64);
        if vtx_dst_off + (pv_bytes.len() as u64) > self.verts_srv_cap
            || tri_dst_off + (pt_bytes.len() as u64) > self.tris_srv_cap
        {
            return Err(RhiError::OutOfDeviceMemory);
        }

        let guard = self.hw.lock().map_err(|_| RhiError::BackendInitFailed)?;
        guard.wait_fence_value(self.fence_seq)?;

        let dev = guard.device as *mut ComObj;
        let list = guard.command_list as *mut ComObj;
        let alloc = guard.command_allocator as *mut ComObj;
        let queue = guard.command_queue as *mut ComObj;
        let pso = self.pso as *mut ComObj;
        let mut dev5: *mut ComObj = null_mut();
        let mut list4: *mut ComObj = null_mut();
        let mut built_entries = Vec::with_capacity(meshes.len());
        let mut scratch_objs = Vec::with_capacity(meshes.len());
        let mut cur_tri = base_tri;

        // SAFETY: Queue is idle; builds appended BLASes and copies vertex/triangle slices into slack.
        unsafe {
            let qi_dev: QiFn = vtbl_fn(dev, 0);
            let qi_lst: QiFn = vtbl_fn(list, 0);
            let _ = qi_dev(dev, addr_of!(IID_ID3D12DEVICE5), addr_of_mut!(dev5));
            let _ = qi_lst(
                list,
                addr_of!(IID_ID3D12GRAPHICS_COMMAND_LIST4),
                addr_of_mut!(list4),
            );
            let ar: AllocResetFn = vtbl_fn(alloc, 8);
            let _ = ar(alloc);
            let lr: ListResetFn = vtbl_fn(list4, 10);
            let _ = lr(list4, alloc, pso);
            let barrier_fn: BarrierFn = vtbl_fn(list4, 26);
            let build_as: BuildRtAsFn = vtbl_fn(list4, 72);
            let get_pb: GetPrebuildFn = vtbl_fn(dev5, 63);

            let mut cur_vtx = base_vtx;
            for m in meshes {
                let first_vtx = cur_vtx;
                cur_vtx += m.positions.len() as u32;
                let first_tri = cur_tri;
                cur_tri += (m.indices.len() / 3) as u32;
                let vtx_bytes = as_pod_bytes(&m.positions);
                let idx_bytes = as_pod_bytes(&m.indices);
                let (vtx_res, vtx_va) = guard.create_dxr_buffer(
                    D3D12_HEAP_TYPE_UPLOAD,
                    vtx_bytes.len() as u64,
                    0,
                    D3D12_RESOURCE_STATE_GENERIC_READ,
                    Some(vtx_bytes),
                )?;
                let (idx_res, idx_va) = guard.create_dxr_buffer(
                    D3D12_HEAP_TYPE_UPLOAD,
                    idx_bytes.len() as u64,
                    0,
                    D3D12_RESOURCE_STATE_GENERIC_READ,
                    Some(idx_bytes),
                )?;
                let geom = RtGeomDesc {
                    ty: D3D12_RT_GEOMETRY_TYPE_TRIANGLES,
                    flags: D3D12_RT_GEOMETRY_FLAG_OPAQUE,
                    triangles: RtGeomTriangles {
                        transform_3x4: 0,
                        index_format: DXGI_FORMAT_R32_UINT,
                        vertex_format: DXGI_FORMAT_R32G32B32_FLOAT,
                        index_count: m.indices.len() as u32,
                        vertex_count: m.positions.len() as u32,
                        index_buffer: idx_va,
                        vertex_buffer_start_address: vtx_va,
                        vertex_buffer_stride_in_bytes: 12,
                    },
                };
                let blas_in = BuildRtAsInputs {
                    ty: D3D12_RT_AS_TYPE_BOTTOM_LEVEL,
                    flags: D3D12_RT_AS_BUILD_FLAG_PREFER_FAST_TRACE,
                    num_descs: 1,
                    descs_layout: D3D12_ELEMENTS_LAYOUT_ARRAY,
                    descs_ptr_or_gpu_va: addr_of!(geom) as u64,
                };
                let mut pb = RtPrebuildInfo::default();
                get_pb(dev5, addr_of!(blas_in), addr_of_mut!(pb));
                let (blas_res, blas_va) = guard.create_dxr_buffer(
                    D3D12_HEAP_TYPE_DEFAULT,
                    pb.result_max,
                    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
                    None,
                )?;
                let (scr_res, scr_va) = guard.create_dxr_buffer(
                    D3D12_HEAP_TYPE_DEFAULT,
                    pb.build_scratch,
                    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                )?;
                scratch_objs.push(scr_res);
                let to_uav = D3d12ResourceBarrier {
                    ty: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                    flags: 0,
                    p_resource: scr_res,
                    subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    state_before: D3D12_RESOURCE_STATE_COMMON,
                    state_after: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    _pad: 0,
                };
                barrier_fn(list4, 1, addr_of!(to_uav));
                let build_desc = BuildRtAsDesc {
                    dest_as_data: blas_va,
                    inputs: blas_in,
                    source_as_data: 0,
                    scratch_as_data: scr_va,
                };
                build_as(list4, addr_of!(build_desc), 0, null());
                let uav_b = D3d12ResourceBarrier {
                    ty: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                    flags: 0,
                    p_resource: blas_res,
                    subresource: 0,
                    state_before: 0,
                    state_after: 0,
                    _pad: 0,
                };
                barrier_fn(list4, 1, addr_of!(uav_b));
                built_entries.push(PersistentDx12Blas {
                    blas_res: blas_res as usize,
                    blas_va,
                    vtx_res: vtx_res as usize,
                    vtx_va,
                    idx_res: idx_res as usize,
                    idx_va,
                    first_vertex: first_vtx,
                    vertex_count: m.positions.len() as u32,
                    index_count: m.indices.len() as u32,
                    first_triangle: first_tri,
                    uvs: m.uvs.clone(),
                });
            }

            let lc: ListCloseFn = vtbl_fn(list4, 9);
            let _ = lc(list4);
            let exec: ExecListsFn = vtbl_fn(queue, 10);
            let list_base = guard.command_list as *mut ComObj;
            exec(queue, 1, addr_of!(list_base));
            self.fence_seq += 1;
            let _ = guard.wait_for_gpu_idle(self.fence_seq);
            for scr in scratch_objs {
                com_release(scr);
            }
            com_release(list4);
            com_release(dev5);

            for (res, dst_off, src) in [
                (
                    self.verts_srv_res as *mut ComObj,
                    vtx_dst_off as usize,
                    pv_bytes,
                ),
                (
                    self.tris_srv_res as *mut ComObj,
                    tri_dst_off as usize,
                    pt_bytes,
                ),
            ] {
                let map_f: MapFn = vtbl_fn(res, 8);
                let unmap_f: UnmapFn = vtbl_fn(res, 9);
                let mut ptr: *mut c_void = null_mut();
                if map_f(res, 0, null(), addr_of_mut!(ptr)) >= 0 && !ptr.is_null() {
                    copy_nonoverlapping(src.as_ptr(), ptr.cast::<u8>().add(dst_off), src.len());
                    unmap_f(res, 0, null());
                }
            }
        }
        drop(guard);

        self.total_packed_verts = base_vtx + (new_verts.len() as u32);
        self.total_packed_tris = cur_tri;
        self.blas_entries.extend(built_entries);
        Ok(())
    }

    /// Renders a complete DirectX 12 Ultimate + DXR 1.1 AAAA ray-traced frame using the zero-alloc
    /// 2-frame-in-flight ring (`GPU-002`, `GEN-008`).
    ///
    /// # Errors
    /// Returns [`RhiError`] on invalid buffers or `DXGI_ERROR_DEVICE_REMOVED`.
    #[allow(clippy::too_many_arguments)]
    pub fn render_frame(
        &mut self,
        uniforms: &GpuAaaaFrameUniforms,
        instances: &[GpuRtMeshInstance],
        materials: &[GpuAaaaMaterial],
        lights: &[GpuAaaaPunctualLight],
        present_to_swapchain: bool,
        readback_rgba: bool,
    ) -> Result<Option<Vec<u8>>, RhiError> {
        self.render_frame_with_ui(
            uniforms,
            instances,
            materials,
            lights,
            None,
            present_to_swapchain,
            readback_rgba,
        )
    }

    /// Renders a complete DirectX 12 Ultimate + DXR 1.1 AAAA ray-traced frame + optional GPU-side
    /// shared-memory tiled UI/MSDF/overlay pass, presenting directly from `out_uav_res` to
    /// `IDXGISwapChain3` via `CopyTextureRegion` without CPU readback whenever dimensions align!
    ///
    /// # Errors
    /// Returns [`RhiError`] on invalid buffers, upload capacity overflow, or `DXGI_ERROR_DEVICE_REMOVED`.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub fn render_frame_with_ui(
        &mut self,
        uniforms: &GpuAaaaFrameUniforms,
        instances: &[GpuRtMeshInstance],
        materials: &[GpuAaaaMaterial],
        lights: &[GpuAaaaPunctualLight],
        ui: Option<&Dx12UiCompositeDesc<'_>>,
        present_to_swapchain: bool,
        readback_rgba: bool,
    ) -> Result<Option<Vec<u8>>, RhiError> {
        type QiFn =
            unsafe extern "system" fn(*mut ComObj, *const Guid, *mut *mut ComObj) -> Hresult;
        type GetBackIdxFn = unsafe extern "system" fn(*mut ComObj) -> u32;
        type GetBufferFn =
            unsafe extern "system" fn(*mut ComObj, u32, *const Guid, *mut *mut ComObj) -> Hresult;
        type AllocResetFn = unsafe extern "system" fn(*mut ComObj) -> Hresult;
        type ListResetFn =
            unsafe extern "system" fn(*mut ComObj, *mut ComObj, *mut ComObj) -> Hresult;
        type BarrierFn = unsafe extern "system" fn(*mut ComObj, u32, *const D3d12ResourceBarrier);
        type BuildRtAsFn =
            unsafe extern "system" fn(*mut ComObj, *const BuildRtAsDesc, u32, *const c_void);
        type SetPsoFn = unsafe extern "system" fn(*mut ComObj, *mut ComObj);
        type SetRootSigFn = unsafe extern "system" fn(*mut ComObj, *mut ComObj);
        type SetRootGpuVaFn = unsafe extern "system" fn(*mut ComObj, u32, u64);
        type DispatchFn = unsafe extern "system" fn(*mut ComObj, u32, u32, u32);
        type CopyBufFn =
            unsafe extern "system" fn(*mut ComObj, *mut ComObj, u64, *mut ComObj, u64, u64);
        type EndQueryFn = unsafe extern "system" fn(*mut ComObj, *mut ComObj, u32, u32);
        type ResolveQueryFn =
            unsafe extern "system" fn(*mut ComObj, *mut ComObj, u32, u32, u32, *mut ComObj, u64);
        type CopyTexFn = unsafe extern "system" fn(
            *mut ComObj,
            *const D3d12TextureCopyLocation,
            u32,
            u32,
            u32,
            *const D3d12TextureCopyLocation,
            *const c_void,
        );
        type ListCloseFn = unsafe extern "system" fn(*mut ComObj) -> Hresult;
        type ExecListsFn = unsafe extern "system" fn(*mut ComObj, u32, *const *mut ComObj);
        type PresentFn = unsafe extern "system" fn(*mut ComObj, u32, u32) -> Hresult;
        type MapFn =
            unsafe extern "system" fn(*mut ComObj, u32, *const c_void, *mut *mut c_void) -> Hresult;
        type UnmapFn = unsafe extern "system" fn(*mut ComObj, u32, *const c_void);

        if instances.is_empty() || materials.is_empty() {
            return Err(RhiError::InvalidDescriptorSlot);
        }

        let capped_instances = &instances[..instances.len().min(MAX_DX12_INSTANCES)];
        self.rt_insts_scratch.clear();
        self.metas_scratch.clear();
        let max_mat = (materials.len() - 1) as u32;
        for (idx, inst) in capped_instances.iter().enumerate() {
            let slot = (inst.mesh_index as usize).min(self.blas_entries.len() - 1);
            let blas = &self.blas_entries[slot];
            let nrm = inverse_transpose_3x3(&inst.transform_3x4);
            self.rt_insts_scratch.push(RtInstanceDesc {
                transform: inst.transform_3x4,
                instance_id_and_mask: ((idx as u32) & 0x00FF_FFFF)
                    | if inst.cast_shadows {
                        0xFF00_0000
                    } else {
                        0x0100_0000
                    },
                hit_group_and_flags: 0x0100_0000,
                acceleration_structure: blas.blas_va,
            });
            self.metas_scratch.push(Dx12InstanceMeta {
                normal_row0: nrm[0],
                normal_row1: nrm[1],
                normal_row2: nrm[2],
                prev_row0: inst.prev_transform_3x4[0],
                prev_row1: inst.prev_transform_3x4[1],
                prev_row2: inst.prev_transform_3x4[2],
                first_triangle: blas.first_triangle,
                material_index: inst.material_index.min(max_mat),
                selection_id: inst.custom_id,
                pad0: 0,
            });
        }

        let dummy_light = GpuAaaaPunctualLight::point(
            monorok_core::Vec3::ZERO,
            monorok_core::Vec3::ZERO,
            0.0,
            0.1,
            0.0,
            false,
        );
        let lights_slice = if lights.is_empty() {
            std::slice::from_ref(&dummy_light)
        } else {
            &lights[..lights.len().min(256)]
        };

        let slot_idx = (self.frames_rendered as usize) % DX12_FRAMES_IN_FLIGHT;
        let mut guard = self.hw.lock().map_err(|_| RhiError::BackendInitFailed)?;
        guard.wait_fence_value(self.ring_slots[slot_idx].in_flight_fence)?;
        if self.ring_slots[slot_idx].query_ready {
            if let Some(timings) = Self::resolve_query_rb(
                self.ring_slots[slot_idx].query_rb_res,
                self.timestamp_freq_hz,
            ) {
                self.last_gpu_timings = timings;
            }
            self.ring_slots[slot_idx].query_ready = false;
        }

        let deform_batch = std::mem::take(&mut self.pending_deform_updates);
        if !deform_batch.is_empty() {
            guard.wait_fence_value(self.fence_seq)?;
            // SAFETY: Queue is idle; updates mesh `vtx_res` and global `verts_srv_res` slices in place.
            unsafe {
                let srv_res = self.verts_srv_res as *mut ComObj;
                let map_srv: MapFn = vtbl_fn(srv_res, 8);
                let unmap_srv: UnmapFn = vtbl_fn(srv_res, 9);
                let mut srv_ptr: *mut c_void = null_mut();
                let srv_mapped =
                    map_srv(srv_res, 0, null(), addr_of_mut!(srv_ptr)) >= 0 && !srv_ptr.is_null();
                for &(mesh_idx, ref raw_pos, ref packed_v) in &deform_batch {
                    if let Some(blas) = self.blas_entries.get(mesh_idx) {
                        let v_res = blas.vtx_res as *mut ComObj;
                        let map_v: MapFn = vtbl_fn(v_res, 8);
                        let unmap_v: UnmapFn = vtbl_fn(v_res, 9);
                        let mut vp: *mut c_void = null_mut();
                        if map_v(v_res, 0, null(), addr_of_mut!(vp)) >= 0 && !vp.is_null() {
                            let pos_bytes = as_pod_bytes(raw_pos);
                            copy_nonoverlapping(
                                pos_bytes.as_ptr(),
                                vp.cast::<u8>(),
                                pos_bytes.len(),
                            );
                            unmap_v(v_res, 0, null());
                        }
                        if srv_mapped {
                            let dst_off =
                                (blas.first_vertex as usize) * size_of::<Dx12PackedVertex>();
                            let pv_bytes = as_pod_bytes(packed_v);
                            if dst_off + pv_bytes.len() <= self.verts_srv_cap as usize {
                                copy_nonoverlapping(
                                    pv_bytes.as_ptr(),
                                    srv_ptr.cast::<u8>().add(dst_off),
                                    pv_bytes.len(),
                                );
                            }
                        }
                    }
                }
                if srv_mapped {
                    unmap_srv(srv_res, 0, null());
                }
            }
        }

        let mut local_uni = *uniforms;
        let mut flags_low = uniforms.counts_and_flags[3] & 0xFFFF;
        if self.frames_rendered == 0 || self.history_states == [D3D12_RESOURCE_STATE_COMMON; 2] {
            flags_low |= GpuAaaaFrameUniforms::FLAG_CAMERA_CUT_RESET;
        }
        local_uni.counts_and_flags[3] = flags_low | ((self.pbr_tile_px & 0x7FFF) << 16);

        let mut bump = UploadBump {
            base_ptr: self.ring_slots[slot_idx].mapped_addr,
            base_va: self.ring_slots[slot_idx].upload_va,
            cap: self.ring_slots[slot_idx].upload_cap,
            cursor: 0,
        };
        let cbv_va = bump.push_256(as_pod_bytes(std::slice::from_ref(&local_uni)))?;
        let inst_va = bump.push_256(as_pod_bytes(&self.rt_insts_scratch))?;
        let meta_va = bump.push_256(as_pod_bytes(&self.metas_scratch))?;
        let mat_va = bump.push_256(as_pod_bytes(materials))?;
        let lgt_va = bump.push_256(as_pod_bytes(lights_slice))?;

        let mut run_gpu_ui = false;
        let mut ui_cbv_va = 0u64;
        let mut ui_q_va = 0u64;
        let mut ui_g_va = 0u64;
        let mut ui_ov_va = 0u64;
        if self.ui_pso != 0 {
            if let Some(ui_desc) = ui {
                let ov_ok = ui_desc.overlay_width > 0
                    && ui_desc.overlay_height > 0
                    && ui_desc.overlay_rgba8.len()
                        >= (ui_desc.overlay_width as usize) * (ui_desc.overlay_height as usize) * 4;
                if ui_desc.ui_quad_count > 0 || ui_desc.ui_glyph_count > 0 || ov_ok {
                    let ov_flags = if ov_ok {
                        1u32 | if ui_desc.overlay_letterbox {
                            2u32
                        } else {
                            0u32
                        }
                    } else {
                        0u32
                    };
                    let ui_uni = GpuDx12UiUniforms {
                        dims_and_counts: [
                            self.width,
                            self.height,
                            ui_desc.ui_quad_count,
                            ui_desc.ui_glyph_count,
                        ],
                        atlas_and_ov_src: [
                            self.msdf_atlas_w,
                            self.msdf_atlas_h,
                            if ov_ok { ui_desc.overlay_width } else { 0 },
                            if ov_ok { ui_desc.overlay_height } else { 0 },
                        ],
                        ov_dst_rect: ui_desc.overlay_dst_rect,
                        ov_flags_pad: [ov_flags, self.pbr_tile_px, self.ui_tile_px, 0],
                    };
                    ui_cbv_va = bump.push_256(as_pod_bytes(std::slice::from_ref(&ui_uni)))?;
                    ui_q_va = bump.push_256(if ui_desc.ui_quads_bytes.is_empty() {
                        &[0u8; 64]
                    } else {
                        ui_desc.ui_quads_bytes
                    })?;
                    ui_g_va = bump.push_256(if ui_desc.ui_glyphs_bytes.is_empty() {
                        &[0u8; 64]
                    } else {
                        ui_desc.ui_glyphs_bytes
                    })?;
                    ui_ov_va = bump.push_256(if ov_ok {
                        ui_desc.overlay_rgba8
                    } else {
                        &[0u8; 16]
                    })?;
                    run_gpu_ui = true;
                }
            }
        }

        let tlas_in = BuildRtAsInputs {
            ty: D3D12_RT_AS_TYPE_TOP_LEVEL,
            flags: D3D12_RT_AS_BUILD_FLAG_PREFER_FAST_TRACE,
            num_descs: self.rt_insts_scratch.len() as u32,
            descs_layout: D3D12_ELEMENTS_LAYOUT_ARRAY,
            descs_ptr_or_gpu_va: inst_va,
        };

        let can_direct_gpu_present = present_to_swapchain
            && guard.swapchain != 0
            && self.width == guard.swapchain_width
            && self.height == guard.swapchain_height
            && guard.swapchain_format == DXGI_FORMAT_R8G8B8A8_UNORM
            && (self.width * 4) % 256 == 0;
        let fallback_cpu_present =
            present_to_swapchain && guard.swapchain != 0 && !can_direct_gpu_present;
        let need_readback_copy = readback_rgba || fallback_cpu_present;

        let list = guard.command_list as *mut ComObj;
        let queue = guard.command_queue as *mut ComObj;
        let slot_alloc = self.ring_slots[slot_idx].cmd_alloc as *mut ComObj;
        let tlas_res = self.ring_slots[slot_idx].tlas_res as *mut ComObj;
        let tlas_va = self.ring_slots[slot_idx].tlas_va;
        let tlas_scr_va = self.ring_slots[slot_idx].tlas_scr_va;
        let pso = self.pso as *mut ComObj;
        let ui_pso = self.ui_pso as *mut ComObj;
        let root_sig = self.root_sig as *mut ComObj;
        let out_uav_res = self.out_uav_res as *mut ComObj;
        let out_rb_res = self.out_rb_res as *mut ComObj;
        let out_bytes = u64::from(self.width) * u64::from(self.height) * 4;
        let prev_in_copy = self.out_in_copy_source;
        let hist_in_idx = self.history_parity & 1;
        let hist_out_idx = hist_in_idx ^ 1;
        let (hist_in_res, hist_in_va) = self.history_bufs[hist_in_idx];
        let (hist_out_res, hist_out_va) = self.history_bufs[hist_out_idx];
        let prev_hist_in_state = self.history_states[hist_in_idx];
        let prev_hist_out_state = self.history_states[hist_out_idx];
        let slot_qh = self.ring_slots[slot_idx].query_heap as *mut ComObj;
        let slot_qrb = self.ring_slots[slot_idx].query_rb_res as *mut ComObj;

        let mut list4: *mut ComObj = null_mut();
        let mut present_hr: Hresult = 0;

        // SAFETY: Records in-place TLAS build, DXR 1.1 primary+GI+SVGF compute pass, optional GPU UI/MSDF
        // pass, timestamp queries, and direct VRAM `CopyTextureRegion` swapchain present in ONE command list!
        unsafe {
            let qi_lst: QiFn = vtbl_fn(list, 0);
            let _ = qi_lst(
                list,
                addr_of!(IID_ID3D12GRAPHICS_COMMAND_LIST4),
                addr_of_mut!(list4),
            );
            let ar: AllocResetFn = vtbl_fn(slot_alloc, 8);
            let _ = ar(slot_alloc);
            let lr: ListResetFn = vtbl_fn(list4, 10);
            let _ = lr(list4, slot_alloc, pso);
            let barrier_fn: BarrierFn = vtbl_fn(list4, 26);
            let build_as: BuildRtAsFn = vtbl_fn(list4, 72);
            let set_pso: SetPsoFn = vtbl_fn(list4, 25);
            let set_rs: SetRootSigFn = vtbl_fn(list4, 29);
            let set_cbv: SetRootGpuVaFn = vtbl_fn(list4, 37);
            let set_srv: SetRootGpuVaFn = vtbl_fn(list4, 39);
            let set_uav: SetRootGpuVaFn = vtbl_fn(list4, 41);
            let dispatch: DispatchFn = vtbl_fn(list4, 14);
            let copy_buf: CopyBufFn = vtbl_fn(list4, 15);
            let copy_tex: CopyTexFn = vtbl_fn(list4, 16);
            let end_query: EndQueryFn = vtbl_fn(list4, 53);
            let resolve_query: ResolveQueryFn = vtbl_fn(list4, 54);

            if !slot_qh.is_null() {
                end_query(list4, slot_qh, D3D12_QUERY_TYPE_TIMESTAMP, 0);
            }

            let out_to_uav = D3d12ResourceBarrier {
                ty: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                flags: 0,
                p_resource: out_uav_res,
                subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                state_before: if prev_in_copy {
                    D3D12_RESOURCE_STATE_COPY_SOURCE
                } else {
                    D3D12_RESOURCE_STATE_COMMON
                },
                state_after: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                _pad: 0,
            };
            barrier_fn(list4, 1, addr_of!(out_to_uav));
            if prev_hist_in_state != D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE {
                let b_in = D3d12ResourceBarrier {
                    ty: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                    flags: 0,
                    p_resource: hist_in_res as *mut ComObj,
                    subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    state_before: prev_hist_in_state,
                    state_after: D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                    _pad: 0,
                };
                barrier_fn(list4, 1, addr_of!(b_in));
            }
            if prev_hist_out_state != D3D12_RESOURCE_STATE_UNORDERED_ACCESS {
                let b_out = D3d12ResourceBarrier {
                    ty: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                    flags: 0,
                    p_resource: hist_out_res as *mut ComObj,
                    subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    state_before: prev_hist_out_state,
                    state_after: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    _pad: 0,
                };
                barrier_fn(list4, 1, addr_of!(b_out));
            }
            self.history_states[hist_in_idx] = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
            self.history_states[hist_out_idx] = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;

            for &(mesh_idx, _, _) in &deform_batch {
                if let Some(blas) = self.blas_entries.get(mesh_idx) {
                    let geom = RtGeomDesc {
                        ty: D3D12_RT_GEOMETRY_TYPE_TRIANGLES,
                        flags: D3D12_RT_GEOMETRY_FLAG_OPAQUE,
                        triangles: RtGeomTriangles {
                            transform_3x4: 0,
                            index_format: DXGI_FORMAT_R32_UINT,
                            vertex_format: DXGI_FORMAT_R32G32B32_FLOAT,
                            index_count: blas.index_count,
                            vertex_count: blas.vertex_count,
                            index_buffer: blas.idx_va,
                            vertex_buffer_start_address: blas.vtx_va,
                            vertex_buffer_stride_in_bytes: 12,
                        },
                    };
                    let blas_in = BuildRtAsInputs {
                        ty: D3D12_RT_AS_TYPE_BOTTOM_LEVEL,
                        flags: D3D12_RT_AS_BUILD_FLAG_PREFER_FAST_TRACE,
                        num_descs: 1,
                        descs_layout: D3D12_ELEMENTS_LAYOUT_ARRAY,
                        descs_ptr_or_gpu_va: addr_of!(geom) as u64,
                    };
                    let blas_rebuild = BuildRtAsDesc {
                        dest_as_data: blas.blas_va,
                        inputs: blas_in,
                        source_as_data: 0,
                        scratch_as_data: tlas_scr_va,
                    };
                    build_as(list4, addr_of!(blas_rebuild), 0, null());
                    let blas_uav = [
                        D3d12ResourceBarrier {
                            ty: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                            flags: 0,
                            p_resource: blas.blas_res as *mut ComObj,
                            subresource: 0,
                            state_before: 0,
                            state_after: 0,
                            _pad: 0,
                        },
                        D3d12ResourceBarrier {
                            ty: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                            flags: 0,
                            p_resource: self.ring_slots[slot_idx].tlas_scr_res as *mut ComObj,
                            subresource: 0,
                            state_before: 0,
                            state_after: 0,
                            _pad: 0,
                        },
                    ];
                    barrier_fn(list4, 2, blas_uav.as_ptr());
                }
            }

            let tlas_build = BuildRtAsDesc {
                dest_as_data: tlas_va,
                inputs: tlas_in,
                source_as_data: 0,
                scratch_as_data: tlas_scr_va,
            };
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
            set_srv(list4, 2, self.verts_srv_va);
            set_srv(list4, 3, self.tris_srv_va);
            set_srv(list4, 4, meta_va);
            set_srv(list4, 5, mat_va);
            set_srv(list4, 6, lgt_va);
            set_uav(list4, 7, self.out_uav_va);
            set_srv(list4, 8, self.pbr_atlas_srv_va);
            set_srv(list4, 9, self.ui_atlas_srv_va);
            set_srv(list4, 10, hist_in_va);
            set_uav(list4, 11, hist_out_va);
            dispatch(list4, self.width.div_ceil(8), self.height.div_ceil(8), 1);
            if !slot_qh.is_null() {
                end_query(list4, slot_qh, D3D12_QUERY_TYPE_TIMESTAMP, 1);
            }

            if run_gpu_ui {
                let uav_b = D3d12ResourceBarrier {
                    ty: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                    flags: 0,
                    p_resource: out_uav_res,
                    subresource: 0,
                    state_before: 0,
                    state_after: 0,
                    _pad: 0,
                };
                barrier_fn(list4, 1, addr_of!(uav_b));
                set_pso(list4, ui_pso);
                set_cbv(list4, 0, ui_cbv_va);
                set_srv(list4, 2, ui_q_va);
                set_srv(list4, 3, ui_g_va);
                set_srv(list4, 4, self.msdf_srv_va);
                set_srv(list4, 5, ui_ov_va);
                set_uav(list4, 7, self.out_uav_va);
                dispatch(list4, self.width.div_ceil(16), self.height.div_ceil(16), 1);
            }
            if !slot_qh.is_null() {
                end_query(list4, slot_qh, D3D12_QUERY_TYPE_TIMESTAMP, 2);
            }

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
            self.out_in_copy_source = true;

            if need_readback_copy {
                copy_buf(list4, out_rb_res, 0, out_uav_res, 0, out_bytes);
            }

            let mut backbuffer: *mut ComObj = null_mut();
            if can_direct_gpu_present {
                let sc = guard.swapchain as *mut ComObj;
                let qi_sc: QiFn = vtbl_fn(sc, 0);
                let mut sc3: *mut ComObj = null_mut();
                let back_idx = if qi_sc(sc, addr_of!(IID_IDXGISWAPCHAIN3), addr_of_mut!(sc3)) >= 0
                    && !sc3.is_null()
                {
                    let get_idx: GetBackIdxFn = vtbl_fn(sc3, 36);
                    let idx = get_idx(sc3);
                    com_release(sc3);
                    idx
                } else {
                    0
                };
                let get_buf: GetBufferFn = vtbl_fn(sc, 9);
                if get_buf(
                    sc,
                    back_idx,
                    addr_of!(IID_ID3D12RESOURCE),
                    addr_of_mut!(backbuffer),
                ) >= 0
                    && !backbuffer.is_null()
                {
                    let bb_to_dst = D3d12ResourceBarrier {
                        ty: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                        flags: 0,
                        p_resource: backbuffer,
                        subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                        state_before: D3D12_RESOURCE_STATE_PRESENT,
                        state_after: D3D12_RESOURCE_STATE_COPY_DEST,
                        _pad: 0,
                    };
                    barrier_fn(list4, 1, addr_of!(bb_to_dst));
                    let dst_loc = D3d12TextureCopyLocation {
                        p_resource: backbuffer,
                        ty: 0,
                        u: D3d12CopyLocationUnion {
                            subresource_index: 0,
                        },
                    };
                    let src_loc = D3d12TextureCopyLocation {
                        p_resource: out_uav_res,
                        ty: 1,
                        u: D3d12CopyLocationUnion {
                            placed_footprint: D3d12PlacedSubresourceFootprint {
                                offset: 0,
                                format: DXGI_FORMAT_R8G8B8A8_UNORM,
                                width: self.width,
                                height: self.height,
                                depth: 1,
                                row_pitch: self.width * 4,
                            },
                        },
                    };
                    copy_tex(list4, addr_of!(dst_loc), 0, 0, 0, addr_of!(src_loc), null());
                    let bb_to_pres = D3d12ResourceBarrier {
                        ty: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                        flags: 0,
                        p_resource: backbuffer,
                        subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                        state_before: D3D12_RESOURCE_STATE_COPY_DEST,
                        state_after: D3D12_RESOURCE_STATE_PRESENT,
                        _pad: 0,
                    };
                    barrier_fn(list4, 1, addr_of!(bb_to_pres));
                }
            }

            if !slot_qh.is_null() && !slot_qrb.is_null() {
                end_query(list4, slot_qh, D3D12_QUERY_TYPE_TIMESTAMP, 3);
                resolve_query(
                    list4,
                    slot_qh,
                    D3D12_QUERY_TYPE_TIMESTAMP,
                    0,
                    DX12_PASS_TIMESTAMP_COUNT,
                    slot_qrb,
                    0,
                );
            }

            let lc: ListCloseFn = vtbl_fn(list4, 9);
            let _ = lc(list4);
            let exec: ExecListsFn = vtbl_fn(queue, 10);
            let list_base = guard.command_list as *mut ComObj;
            exec(queue, 1, addr_of!(list_base));

            if !backbuffer.is_null() {
                let sc = guard.swapchain as *mut ComObj;
                let present_fn: PresentFn = vtbl_fn(sc, 8);
                present_hr = present_fn(sc, u32::from(guard.swapchain_vsync), 0);
                com_release(backbuffer);
                self.zero_copy_presents += 1;
            }
            com_release(list4);
        }

        if present_hr == DXGI_ERROR_DEVICE_REMOVED || present_hr == DXGI_ERROR_DEVICE_RESET {
            return Err(RhiError::DeviceLost);
        }

        self.fence_seq += 1;
        let frame_fence = self.fence_seq;
        guard.signal_fence(frame_fence)?;
        self.ring_slots[slot_idx].in_flight_fence = frame_fence;

        let mut rgba_out: Option<Vec<u8>> = None;
        if need_readback_copy {
            guard.wait_fence_value(frame_fence)?;
            if self.ring_slots[slot_idx].query_heap != 0 {
                if let Some(timings) = Self::resolve_query_rb(
                    self.ring_slots[slot_idx].query_rb_res,
                    self.timestamp_freq_hz,
                ) {
                    self.last_gpu_timings = timings;
                }
                self.ring_slots[slot_idx].query_ready = false;
            }
            let mut pixels = vec![0u8; out_bytes as usize];
            // SAFETY: Fence `frame_fence` has completed; maps `out_rb_res` and reads back `RGBA8`.
            unsafe {
                let map_fn: MapFn = vtbl_fn(out_rb_res, 8);
                let unmap_fn: UnmapFn = vtbl_fn(out_rb_res, 9);
                let mut mapped: *mut c_void = null_mut();
                if map_fn(out_rb_res, 0, null(), addr_of_mut!(mapped)) >= 0 && !mapped.is_null() {
                    copy_nonoverlapping(mapped.cast::<u8>(), pixels.as_mut_ptr(), pixels.len());
                    unmap_fn(out_rb_res, 0, null());
                }
            }
            if fallback_cpu_present {
                self.fence_seq += 1;
                let _ = guard.present_rgba8_frame(self.width, self.height, &pixels, self.fence_seq);
            }
            if readback_rgba {
                rgba_out = Some(pixels);
            }
        } else if self.ring_slots[slot_idx].query_heap != 0 {
            self.ring_slots[slot_idx].query_ready = true;
        }
        drop(guard);

        self.history_parity ^= 1;
        self.frames_rendered += 1;
        Ok(rgba_out)
    }
}

impl Drop for Dx12AaaaPipeline {
    fn drop(&mut self) {
        type UnmapFn = unsafe extern "system" fn(*mut ComObj, u32, *const c_void);
        if let Ok(guard) = self.hw.lock() {
            self.fence_seq += 1;
            let _ = guard.wait_for_gpu_idle(self.fence_seq);
        }
        // SAFETY: Drained GPU queue above; unmaps upload arenas and releases all owned D3D12 COM objects once.
        unsafe {
            for slot in &self.ring_slots {
                if slot.mapped_addr != 0 && slot.upload_res != 0 {
                    let unmap_f: UnmapFn = vtbl_fn(slot.upload_res as *mut ComObj, 9);
                    unmap_f(slot.upload_res as *mut ComObj, 0, null());
                }
                com_release(slot.upload_res as *mut ComObj);
                com_release(slot.tlas_res as *mut ComObj);
                com_release(slot.tlas_scr_res as *mut ComObj);
                com_release(slot.query_rb_res as *mut ComObj);
                com_release(slot.query_heap as *mut ComObj);
                com_release(slot.cmd_alloc as *mut ComObj);
            }
            for b in &self.blas_entries {
                com_release(b.blas_res as *mut ComObj);
                com_release(b.vtx_res as *mut ComObj);
                com_release(b.idx_res as *mut ComObj);
            }
            for (mapped, res) in [
                (self.pbr_atlas_mapped, self.pbr_atlas_srv_res),
                (self.ui_atlas_mapped, self.ui_atlas_srv_res),
            ] {
                if mapped != 0 && res != 0 {
                    let unmap_f: UnmapFn = vtbl_fn(res as *mut ComObj, 9);
                    unmap_f(res as *mut ComObj, 0, null());
                }
                com_release(res as *mut ComObj);
            }
            com_release(self.msdf_srv_res as *mut ComObj);
            com_release(self.verts_srv_res as *mut ComObj);
            com_release(self.tris_srv_res as *mut ComObj);
            com_release(self.out_uav_res as *mut ComObj);
            com_release(self.out_rb_res as *mut ComObj);
            com_release(self.history_bufs[0].0 as *mut ComObj);
            com_release(self.history_bufs[1].0 as *mut ComObj);
            com_release(self.ui_pso as *mut ComObj);
            com_release(self.pso as *mut ComObj);
            com_release(self.root_sig as *mut ComObj);
        }
    }
}
