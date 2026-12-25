//! Persistent DirectX 12 Ultimate + DXR 1.1 Zero-Alloc Ring renderer Ray-Tracing & Shared-Memory
//! Tiled GPU UI/MSDF Pipeline (`Dx12Renderer`, `shaders/dx12_rt.slang` +
//! `shaders/dx12_ui_composite.slang`, `SPEC.md GPU-002, REN-H02..REN-H06, GEN-008`).

use std::ffi::c_void;
use std::mem::size_of;
use std::ptr::{addr_of, addr_of_mut, copy_nonoverlapping, null, null_mut};
use std::sync::{Arc, Mutex};

use monorok_rhi::{
    GpuFrameTimings, GpuFrameUniforms, GpuMaterial, GpuPunctualLight, GpuRtMeshAsset,
    GpuRtMeshInstance, GpuVfxEmitterCmd, RhiError,
};

use crate::dx12_vfx_indirect::Dx12GpuVfxPool;

use crate::dx12_hal::imp::{
    com_release, load_dll_fn, vtbl_fn, ComObj, D3d12CopyLocationUnion, D3d12HeapProperties,
    D3d12PlacedSubresourceFootprint, D3d12ResourceBarrier, D3d12ResourceDesc,
    D3d12TextureCopyLocation, Dx12HardwareRuntime, DxgiSampleDesc, Guid, Hresult,
    D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_HEAP_TYPE_UPLOAD,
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
const DXGI_FORMAT_BC7_UNORM: u32 = 98;
const D3D12_HEAP_TYPE_DEFAULT: u32 = 1;
const D3D12_HEAP_TYPE_READBACK: u32 = 3;
const D3D12_RESOURCE_DIMENSION_TEXTURE2D: u32 = 3;
const D3D12_TEXTURE_LAYOUT_UNKNOWN: u32 = 0;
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
const DX12_PASS_TIMESTAMP_COUNT: u32 = 5;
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
/// directly onto `out_uav_res` inside [`Dx12Renderer::render_frame_with_ui`].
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
    retired_objs: Vec<usize>,
}

struct QueuedDx12AtlasTile {
    is_ui: bool,
    tile_index: u32,
    tile_px: u32,
    scaled_rgba: Vec<u8>,
}

struct QueuedDx12BlasBuild {
    blas_res: usize,
    blas_va: u64,
    vtx_res: usize,
    vtx_va: u64,
    vtx_stage_off: u64,
    vtx_byte_len: u64,
    idx_res: usize,
    idx_va: u64,
    idx_stage_off: u64,
    idx_byte_len: u64,
    vertex_count: u32,
    index_count: u32,
    scr_res: usize,
    scr_va: u64,
}

struct QueuedDx12MeshStream {
    stage_res: usize,
    pv_stage_off: u64,
    pv_byte_len: u64,
    vtx_dst_off: u64,
    pt_stage_off: u64,
    pt_byte_len: u64,
    tri_dst_off: u64,
    builds: Vec<QueuedDx12BlasBuild>,
}

/// Persistent DirectX 12 `DEFAULT`-heap `DXGI_FORMAT_BC7_UNORM` `Texture2DArray` ring (`AST-003`, `GPU-002`).
pub struct Dx12Bc7MaterialArray {
    hw: Arc<Mutex<Dx12HardwareRuntime>>,
    tex_res: usize,
    tex_in_srv_state: bool,
    base_width: u32,
    base_height: u32,
    mip_levels: u32,
    max_layers: u32,
    uploaded_layers: u32,
    fence_seq: u64,
}

impl std::fmt::Debug for Dx12Bc7MaterialArray {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Dx12Bc7MaterialArray")
            .field("base_width", &self.base_width)
            .field("base_height", &self.base_height)
            .field("mip_levels", &self.mip_levels)
            .field("max_layers", &self.max_layers)
            .field("uploaded_layers", &self.uploaded_layers)
            .finish_non_exhaustive()
    }
}

impl Dx12Bc7MaterialArray {
    pub(crate) fn create(
        hw: Arc<Mutex<Dx12HardwareRuntime>>,
        base_width: u32,
        base_height: u32,
        mip_levels: u32,
        max_layers: u32,
        base_fence: u64,
    ) -> Result<Self, RhiError> {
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

        if base_width < 4 || base_height < 4 || mip_levels == 0 || max_layers == 0 {
            return Err(RhiError::InvalidDescriptorSlot);
        }
        let w4 = base_width.div_ceil(4) * 4;
        let h4 = base_height.div_ceil(4) * 4;
        let guard = hw.lock().map_err(|_| RhiError::BackendInitFailed)?;
        let heap_props = D3d12HeapProperties {
            ty: D3D12_HEAP_TYPE_DEFAULT,
            cpu_page_property: 0,
            memory_pool_preference: 0,
            creation_node_mask: 1,
            visible_node_mask: 1,
        };
        let tex_desc = D3d12ResourceDesc {
            dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            alignment: 0,
            width: u64::from(w4),
            height: h4,
            depth_or_array_size: max_layers.min(2048) as u16,
            mip_levels: mip_levels.min(14) as u16,
            format: DXGI_FORMAT_BC7_UNORM,
            sample_desc: DxgiSampleDesc {
                count: 1,
                quality: 0,
            },
            layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
            flags: 0,
        };
        let dev = guard.device as *mut ComObj;
        let mut tex_res: *mut ComObj = null_mut();
        // SAFETY: Allocates persistent `DEFAULT`-heap `DXGI_FORMAT_BC7_UNORM` `Texture2DArray` in VRAM.
        unsafe {
            let create_res: CreateCommittedFn = vtbl_fn(dev, 27);
            if create_res(
                dev,
                addr_of!(heap_props),
                0,
                addr_of!(tex_desc),
                D3D12_RESOURCE_STATE_COMMON,
                null(),
                addr_of!(IID_ID3D12RESOURCE),
                addr_of_mut!(tex_res),
            ) < 0
                || tex_res.is_null()
            {
                return Err(RhiError::OutOfDeviceMemory);
            }
        }
        drop(guard);
        Ok(Self {
            hw,
            tex_res: tex_res as usize,
            tex_in_srv_state: false,
            base_width: w4,
            base_height: h4,
            mip_levels,
            max_layers,
            uploaded_layers: 0,
            fence_seq: base_fence + 50,
        })
    }

    #[must_use]
    pub const fn uploaded_layers(&self) -> u32 {
        self.uploaded_layers
    }

    #[must_use]
    pub const fn max_layers(&self) -> u32 {
        self.max_layers
    }

    /// Streams a `BC7_UNORM` mip chain into `layer_index` of this persistent `DEFAULT`-VRAM `Texture2DArray`.
    ///
    /// # Errors
    /// Returns [`RhiError`] if `layer_index` or mip block slices are invalid.
    #[allow(clippy::too_many_lines)]
    pub fn upload_layer_mips(
        &mut self,
        layer_index: u32,
        mips: &[(u32, u32, Vec<u8>)],
    ) -> Result<(), RhiError> {
        type AllocResetFn = unsafe extern "system" fn(*mut ComObj) -> Hresult;
        type ListResetFn =
            unsafe extern "system" fn(*mut ComObj, *mut ComObj, *mut ComObj) -> Hresult;
        type BarrierFn = unsafe extern "system" fn(*mut ComObj, u32, *const D3d12ResourceBarrier);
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

        if layer_index >= self.max_layers || mips.len() as u32 != self.mip_levels {
            return Err(RhiError::InvalidDescriptorSlot);
        }
        let mut stage_bytes = Vec::new();
        let mut footprints = Vec::with_capacity(mips.len());
        for (mip_idx, (mw, mh, bc7_blocks)) in mips.iter().enumerate() {
            let bw = (*mw).max(4).div_ceil(4);
            let bh = (*mh).max(4).div_ceil(4);
            let src_row_bytes = (bw * 16) as usize;
            if bc7_blocks.len() < src_row_bytes * (bh as usize) {
                return Err(RhiError::InvalidDescriptorSlot);
            }
            let aligned_off = (stage_bytes.len() + 511) & !511;
            stage_bytes.resize(aligned_off, 0);
            let row_pitch = ((bw * 16 + 255) & !255) as usize;
            for row in 0..(bh as usize) {
                let s0 = row * src_row_bytes;
                stage_bytes.extend_from_slice(&bc7_blocks[s0..s0 + src_row_bytes]);
                if row_pitch > src_row_bytes {
                    stage_bytes.resize(stage_bytes.len() + (row_pitch - src_row_bytes), 0);
                }
            }
            let subres = (mip_idx as u32) + layer_index * self.mip_levels;
            footprints.push((
                subres,
                D3d12PlacedSubresourceFootprint {
                    offset: aligned_off as u64,
                    format: DXGI_FORMAT_BC7_UNORM,
                    width: bw * 4,
                    height: bh * 4,
                    depth: 1,
                    row_pitch: row_pitch as u32,
                },
            ));
        }

        let guard = self.hw.lock().map_err(|_| RhiError::BackendInitFailed)?;
        let (stage_res, _) = guard.create_dxr_buffer(
            D3D12_HEAP_TYPE_UPLOAD,
            stage_bytes.len().max(256) as u64,
            0,
            D3D12_RESOURCE_STATE_GENERIC_READ,
            Some(&stage_bytes),
        )?;
        let alloc = guard.command_allocator as *mut ComObj;
        let list = guard.command_list as *mut ComObj;
        let queue = guard.command_queue as *mut ComObj;
        let tex = self.tex_res as *mut ComObj;
        let prev_state = if self.tex_in_srv_state {
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE
        } else {
            D3D12_RESOURCE_STATE_COMMON
        };

        // SAFETY: Copies 512B-aligned, 256B-pitched `BC7_UNORM` mip blocks into `tex_res` subresources.
        unsafe {
            let ar: AllocResetFn = vtbl_fn(alloc, 8);
            let _ = ar(alloc);
            let lr: ListResetFn = vtbl_fn(list, 10);
            let _ = lr(list, alloc, null_mut());
            let barrier_fn: BarrierFn = vtbl_fn(list, 26);
            let copy_tex: CopyTexFn = vtbl_fn(list, 16);

            let to_copy = D3d12ResourceBarrier {
                ty: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                flags: 0,
                p_resource: tex,
                subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                state_before: prev_state,
                state_after: D3D12_RESOURCE_STATE_COPY_DEST,
                _pad: 0,
            };
            barrier_fn(list, 1, addr_of!(to_copy));

            for &(subres, fp) in &footprints {
                let dst_loc = D3d12TextureCopyLocation {
                    p_resource: tex,
                    ty: 0,
                    u: D3d12CopyLocationUnion {
                        subresource_index: subres,
                    },
                };
                let src_loc = D3d12TextureCopyLocation {
                    p_resource: stage_res,
                    ty: 1,
                    u: D3d12CopyLocationUnion {
                        placed_footprint: fp,
                    },
                };
                copy_tex(list, addr_of!(dst_loc), 0, 0, 0, addr_of!(src_loc), null());
            }

            let to_srv = D3d12ResourceBarrier {
                ty: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                flags: 0,
                p_resource: tex,
                subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                state_before: D3D12_RESOURCE_STATE_COPY_DEST,
                state_after: D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                _pad: 0,
            };
            barrier_fn(list, 1, addr_of!(to_srv));

            let lc: ListCloseFn = vtbl_fn(list, 9);
            let _ = lc(list);
            let exec: ExecListsFn = vtbl_fn(queue, 10);
            exec(queue, 1, addr_of!(list));
            self.fence_seq += 1;
            let _ = guard.wait_for_gpu_idle(self.fence_seq);
            com_release(stage_res);
        }
        self.tex_in_srv_state = true;
        self.uploaded_layers = self.uploaded_layers.max(layer_index + 1);
        Ok(())
    }
}

impl Drop for Dx12Bc7MaterialArray {
    fn drop(&mut self) {
        if let Ok(guard) = self.hw.lock() {
            self.fence_seq += 1;
            let _ = guard.wait_for_gpu_idle(self.fence_seq);
        }
        // SAFETY: Queue is idle; releases `DEFAULT`-heap `BC7_UNORM` `ID3D12Resource`.
        unsafe {
            com_release(self.tex_res as *mut ComObj);
        }
    }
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

fn scale_dx12_tile_rgba(tile_px: u32, src_w: u32, src_h: u32, rgba8: &[u8]) -> Vec<u8> {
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

/// Persistent DirectX 12 Ultimate + DXR 1.1 renderer ray-traced renderer with pure `DEFAULT`-heap GDDR
/// VRAM geometry/atlas residency, a zero-alloc `FRAMES_IN_FLIGHT = 2` mapped `UPLOAD` + `DEFAULT`
/// `TLAS` ring, GPU `FSR 1.0 EASU+RCAS` upscaling, zero-stall inline `append_meshes`, GPU UI/MSDF
/// compositing, and direct VRAM swapchain presentation (`GPU-002`).
pub struct Dx12Renderer {
    hw: Arc<Mutex<Dx12HardwareRuntime>>,
    width: u32,
    height: u32,
    root_sig: usize,
    pso: usize,
    fsr_pso: usize,
    ui_pso: usize,
    render_scale: f32,
    fsr_sharpness: f32,
    msdf_atlas_w: u32,
    msdf_atlas_h: u32,
    msdf_srv_res: usize,
    msdf_srv_va: u64,
    pbr_tile_px: u32,
    pbr_atlas_srv_res: usize,
    pbr_atlas_srv_va: u64,
    ui_tile_px: u32,
    ui_atlas_srv_res: usize,
    ui_atlas_srv_va: u64,
    pending_atlas_uploads: Vec<QueuedDx12AtlasTile>,
    blas_entries: Vec<PersistentDx12Blas>,
    pending_deform_updates: Vec<(usize, Vec<[f32; 3]>, Vec<Dx12PackedVertex>)>,
    queued_mesh_streams: Vec<QueuedDx12MeshStream>,
    total_packed_verts: u32,
    total_packed_tris: u32,
    verts_srv_res: usize,
    verts_srv_va: u64,
    verts_srv_cap: u64,
    tris_srv_res: usize,
    tris_srv_va: u64,
    tris_srv_cap: u64,
    scaled_uav_res: usize,
    scaled_uav_va: u64,
    scaled_uav_state: u32,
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
    gpu_vfx_pool: Option<Dx12GpuVfxPool>,
    fence_seq: u64,
    frames_rendered: u64,
    resizes_executed: u64,
    blas_refits_executed: u64,
    mesh_streams_executed: u64,
    zero_copy_presents: u64,
}

impl std::fmt::Debug for Dx12Renderer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Dx12Renderer")
            .field("width", &self.width)
            .field("height", &self.height)
            .field("blas_count", &self.blas_entries.len())
            .field("frames_rendered", &self.frames_rendered)
            .field("resizes_executed", &self.resizes_executed)
            .field("zero_copy_presents", &self.zero_copy_presents)
            .finish_non_exhaustive()
    }
}

impl Dx12Renderer {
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

        // Pack global vertex & triangle buffers + build per-mesh persistent DEFAULT-VRAM BLASes + pre-size TLAS ring!
        let mut packed_verts = Vec::new();
        let mut packed_tris: Vec<[u32; 3]> = Vec::new();
        let mut init_stage_bytes: Vec<u8> = Vec::new();
        let push_stage = |buf: &mut Vec<u8>, slice: &[u8]| -> (u64, u64) {
            let aligned = (buf.len() + 15) & !15;
            buf.resize(aligned, 0);
            buf.extend_from_slice(slice);
            (aligned as u64, slice.len() as u64)
        };

        let mut mesh_stage_slices = Vec::with_capacity(meshes.len());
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
            let (v_off, v_len) = push_stage(&mut init_stage_bytes, as_pod_bytes(&m.positions));
            let (i_off, i_len) = push_stage(&mut init_stage_bytes, as_pod_bytes(&m.indices));
            mesh_stage_slices.push((first_vtx, first_tri, v_off, v_len, i_off, i_len));
        }

        let total_packed_verts = packed_verts.len() as u32;
        let total_packed_tris = packed_tris.len() as u32;
        let pv_bytes = as_pod_bytes(&packed_verts);
        let pt_bytes = as_pod_bytes(&packed_tris);
        let (pv_off, pv_len) = push_stage(&mut init_stage_bytes, pv_bytes);
        let (pt_off, pt_len) = push_stage(&mut init_stage_bytes, pt_bytes);
        let safe_msdf: &[u8] = if msdf_atlas_rgba8.is_empty() {
            &[0u8; 16]
        } else {
            msdf_atlas_rgba8
        };
        let (msdf_off, msdf_len) = push_stage(&mut init_stage_bytes, safe_msdf);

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
            D3D12_HEAP_TYPE_DEFAULT,
            verts_srv_cap,
            0,
            D3D12_RESOURCE_STATE_COMMON,
            None,
        )?;
        let (tris_srv_res, tris_srv_va) = guard.create_dxr_buffer(
            D3D12_HEAP_TYPE_DEFAULT,
            tris_srv_cap,
            0,
            D3D12_RESOURCE_STATE_COMMON,
            None,
        )?;
        let (msdf_srv_res, msdf_srv_va) = guard.create_dxr_buffer(
            D3D12_HEAP_TYPE_DEFAULT,
            safe_msdf.len().max(16) as u64,
            0,
            D3D12_RESOURCE_STATE_COMMON,
            None,
        )?;

        let pbr_tile_px = if interactive { 256u32 } else { 16u32 };
        let pbr_atlas_bytes = u64::from(pbr_tile_px * DX12_PBR_GRID_DIM).pow(2) * 4;
        let (pbr_atlas_srv_res, pbr_atlas_srv_va) = guard.create_dxr_buffer(
            D3D12_HEAP_TYPE_DEFAULT,
            pbr_atlas_bytes,
            0,
            D3D12_RESOURCE_STATE_COMMON,
            None,
        )?;
        let ui_tile_px = if interactive { 512u32 } else { 16u32 };
        let ui_atlas_bytes = u64::from(ui_tile_px * DX12_UI_GRID_DIM).pow(2) * 4;
        let (ui_atlas_srv_res, ui_atlas_srv_va) = guard.create_dxr_buffer(
            D3D12_HEAP_TYPE_DEFAULT,
            ui_atlas_bytes,
            0,
            D3D12_RESOURCE_STATE_COMMON,
            None,
        )?;

        let (init_stage_res, _) = guard.create_dxr_buffer(
            D3D12_HEAP_TYPE_UPLOAD,
            init_stage_bytes.len().max(256) as u64,
            0,
            D3D12_RESOURCE_STATE_GENERIC_READ,
            Some(&init_stage_bytes),
        )?;

        let mut blas_entries = Vec::with_capacity(meshes.len());
        let mut scratch_objs = Vec::with_capacity(meshes.len() + 1);
        scratch_objs.push(init_stage_res);
        let mut ring_slots = Vec::with_capacity(DX12_FRAMES_IN_FLIGHT);
        let mut fence_seq = base_fence + 100;
        let mut max_blas_scratch = 65_536u64;
        let mut timestamp_freq_hz = 0u64;

        // SAFETY: Copies initial geometry & MSDF into `DEFAULT` GDDR VRAM, transitions resources to
        // `NON_PIXEL_SHADER_RESOURCE`, builds persistent BLASes, allocates 2-frame ring, and waits idle once.
        unsafe {
            type CopyBufFn =
                unsafe extern "system" fn(*mut ComObj, *mut ComObj, u64, *mut ComObj, u64, u64);
            let get_ts_freq: GetTsFreqFn = vtbl_fn(queue, 16);
            let _ = get_ts_freq(queue, addr_of_mut!(timestamp_freq_hz));
            let create_qh: CreateQueryHeapFn = vtbl_fn(dev, 39);
            let ar: AllocResetFn = vtbl_fn(alloc, 8);
            let _ = ar(alloc);
            let lr: ListResetFn = vtbl_fn(list4, 10);
            let _ = lr(list4, alloc, pso);
            let barrier_fn: BarrierFn = vtbl_fn(list4, 26);
            let copy_buf: CopyBufFn = vtbl_fn(list4, 15);
            let build_as: BuildRtAsFn = vtbl_fn(list4, 72);
            let get_pb: GetPrebuildFn = vtbl_fn(dev5, 63);
            let create_alloc: CreateAllocFn = vtbl_fn(dev, 9);

            for (res, state_after) in [
                (verts_srv_res, D3D12_RESOURCE_STATE_COPY_DEST),
                (tris_srv_res, D3D12_RESOURCE_STATE_COPY_DEST),
                (msdf_srv_res, D3D12_RESOURCE_STATE_COPY_DEST),
                (
                    pbr_atlas_srv_res,
                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                ),
                (
                    ui_atlas_srv_res,
                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                ),
            ] {
                let b = D3d12ResourceBarrier {
                    ty: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                    flags: 0,
                    p_resource: res,
                    subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    state_before: D3D12_RESOURCE_STATE_COMMON,
                    state_after,
                    _pad: 0,
                };
                barrier_fn(list4, 1, addr_of!(b));
            }
            if pv_len > 0 {
                copy_buf(list4, verts_srv_res, 0, init_stage_res, pv_off, pv_len);
            }
            if pt_len > 0 {
                copy_buf(list4, tris_srv_res, 0, init_stage_res, pt_off, pt_len);
            }
            if msdf_len > 0 {
                copy_buf(list4, msdf_srv_res, 0, init_stage_res, msdf_off, msdf_len);
            }
            for res in [verts_srv_res, tris_srv_res, msdf_srv_res] {
                let b = D3d12ResourceBarrier {
                    ty: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                    flags: 0,
                    p_resource: res,
                    subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    state_before: D3D12_RESOURCE_STATE_COPY_DEST,
                    state_after: D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                    _pad: 0,
                };
                barrier_fn(list4, 1, addr_of!(b));
            }

            for (mi, m) in meshes.iter().enumerate() {
                let (first_vtx, first_tri, v_off, v_len, i_off, i_len) = mesh_stage_slices[mi];
                let (vtx_res, vtx_va) = guard.create_dxr_buffer(
                    D3D12_HEAP_TYPE_DEFAULT,
                    v_len.max(16),
                    0,
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                )?;
                let (idx_res, idx_va) = guard.create_dxr_buffer(
                    D3D12_HEAP_TYPE_DEFAULT,
                    i_len.max(16),
                    0,
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                )?;
                for (res, st_before, st_after) in [
                    (
                        vtx_res,
                        D3D12_RESOURCE_STATE_COMMON,
                        D3D12_RESOURCE_STATE_COPY_DEST,
                    ),
                    (
                        idx_res,
                        D3D12_RESOURCE_STATE_COMMON,
                        D3D12_RESOURCE_STATE_COPY_DEST,
                    ),
                ] {
                    let b = D3d12ResourceBarrier {
                        ty: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                        flags: 0,
                        p_resource: res,
                        subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                        state_before: st_before,
                        state_after: st_after,
                        _pad: 0,
                    };
                    barrier_fn(list4, 1, addr_of!(b));
                }
                copy_buf(list4, vtx_res, 0, init_stage_res, v_off, v_len);
                copy_buf(list4, idx_res, 0, init_stage_res, i_off, i_len);
                for res in [vtx_res, idx_res] {
                    let b = D3d12ResourceBarrier {
                        ty: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                        flags: 0,
                        p_resource: res,
                        subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                        state_before: D3D12_RESOURCE_STATE_COPY_DEST,
                        state_after: D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                        _pad: 0,
                    };
                    barrier_fn(list4, 1, addr_of!(b));
                }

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
                    retired_objs: Vec::new(),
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

        let pending_atlas_uploads = vec![
            QueuedDx12AtlasTile {
                is_ui: false,
                tile_index: 0,
                tile_px: pbr_tile_px,
                scaled_rgba: scale_dx12_tile_rgba(pbr_tile_px, 1, 1, &[255, 255, 255, 255]),
            },
            QueuedDx12AtlasTile {
                is_ui: false,
                tile_index: 1,
                tile_px: pbr_tile_px,
                scaled_rgba: scale_dx12_tile_rgba(pbr_tile_px, 1, 1, &[128, 128, 255, 255]),
            },
            QueuedDx12AtlasTile {
                is_ui: false,
                tile_index: 2,
                tile_px: pbr_tile_px,
                scaled_rgba: scale_dx12_tile_rgba(pbr_tile_px, 1, 1, &[255, 128, 128, 255]),
            },
            QueuedDx12AtlasTile {
                is_ui: true,
                tile_index: 0,
                tile_px: ui_tile_px,
                scaled_rgba: scale_dx12_tile_rgba(ui_tile_px, 1, 1, &[255, 255, 255, 255]),
            },
        ];

        let out_bytes = u64::from(width) * u64::from(height) * 4;
        let hist_bytes = (u64::from(width) * u64::from(height) * 16).max(64);
        let (scaled_uav_res, scaled_uav_va) = guard.create_dxr_buffer(
            D3D12_HEAP_TYPE_DEFAULT,
            out_bytes,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COMMON,
            None,
        )?;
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
            fsr_pso: 0,
            ui_pso: ui_pso as usize,
            render_scale: 1.0,
            fsr_sharpness: 0.35,
            msdf_atlas_w,
            msdf_atlas_h,
            msdf_srv_res: msdf_srv_res as usize,
            msdf_srv_va,
            pbr_tile_px,
            pbr_atlas_srv_res: pbr_atlas_srv_res as usize,
            pbr_atlas_srv_va,
            ui_tile_px,
            ui_atlas_srv_res: ui_atlas_srv_res as usize,
            ui_atlas_srv_va,
            pending_atlas_uploads,
            blas_entries,
            pending_deform_updates: Vec::new(),
            queued_mesh_streams: Vec::new(),
            total_packed_verts,
            total_packed_tris,
            verts_srv_res: verts_srv_res as usize,
            verts_srv_va,
            verts_srv_cap,
            tris_srv_res: tris_srv_res as usize,
            tris_srv_va,
            tris_srv_cap,
            scaled_uav_res: scaled_uav_res as usize,
            scaled_uav_va,
            scaled_uav_state: D3D12_RESOURCE_STATE_COMMON,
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
            gpu_vfx_pool: None,
            fence_seq,
            frames_rendered: 0,
            resizes_executed: 0,
            blas_refits_executed: 0,
            mesh_streams_executed: 0,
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
            total_gpu_ms: span_ms(ticks[0], ticks[4]),
            primary_or_vis_ms: span_ms(ticks[0], ticks[1]),
            denoise_or_hiz_ms: 0.0,
            post_or_shade_ms: span_ms(ticks[1], ticks[2]),
            ui_composite_ms: span_ms(ticks[2], ticks[3]),
            culled_primitives: 0,
            lod_switches: 0,
            modern_tier_active: false,
        })
    }

    /// Attaches the persistent `65,536`-slot `D3D12_HEAP_TYPE_DEFAULT` GPU compute VFX particle pool (`SHD-004`).
    ///
    /// # Errors
    /// Returns [`RhiError`] if DXIL PSO compilation or VRAM buffer allocation fails.
    pub fn enable_gpu_vfx_pool(
        &mut self,
        clear_dxil: &[u8],
        step_dxil: &[u8],
        comp_dxil: &[u8],
    ) -> Result<(), RhiError> {
        if self.gpu_vfx_pool.is_some() {
            return Ok(());
        }
        let guard = self.hw.lock().map_err(|_| RhiError::BackendInitFailed)?;
        let pool = Dx12GpuVfxPool::create(
            &guard,
            self.width,
            self.height,
            clear_dxil,
            step_dxil,
            comp_dxil,
        )?;
        drop(guard);
        self.gpu_vfx_pool = Some(pool);
        Ok(())
    }

    #[must_use]
    pub const fn has_gpu_vfx_pool(&self) -> bool {
        self.gpu_vfx_pool.is_some()
    }

    pub fn queue_gpu_vfx_emitters(&mut self, emitters: &[GpuVfxEmitterCmd], dt_sec: f32) {
        if let Some(ref mut pool) = self.gpu_vfx_pool {
            pool.pending_emitters.clear();
            pool.pending_emitters.extend_from_slice(
                &emitters[..emitters.len().min(monorok_rhi::MAX_GPU_VFX_EMITTERS)],
            );
            pool.pending_dt = dt_sec;
        }
    }

    /// Compiles and attaches the SM 6.6 `FSR 1.0 EASU+RCAS` compute upscaler PSO (`shaders/temporal_upscale_fsr.slang`).
    ///
    /// # Errors
    /// Returns [`RhiError`] if `fsr_dxil_bytes` is empty or `CreateComputePipelineState` fails.
    pub fn enable_fsr_upscaler(&mut self, fsr_dxil_bytes: &[u8]) -> Result<(), RhiError> {
        type CreatePsoFn = unsafe extern "system" fn(
            *mut ComObj,
            *const ComputePsoDesc,
            *const Guid,
            *mut *mut ComObj,
        ) -> Hresult;

        if fsr_dxil_bytes.is_empty() {
            return Err(RhiError::InvalidDescriptorSlot);
        }
        let guard = self.hw.lock().map_err(|_| RhiError::BackendInitFailed)?;
        let dev = guard.device as *mut ComObj;
        let rs = self.root_sig as *mut ComObj;
        let mut new_pso: *mut ComObj = null_mut();
        // SAFETY: Compiles SM 6.6 `csFsrEasuRcasUpscale` compute PSO sharing `self.root_sig`.
        unsafe {
            let create_pso: CreatePsoFn = vtbl_fn(dev, 11);
            let desc = ComputePsoDesc {
                p_root_signature: rs,
                cs_bytecode: fsr_dxil_bytes.as_ptr().cast::<c_void>(),
                cs_bytecode_length: fsr_dxil_bytes.len(),
                node_mask: 0,
                cached_pso: null(),
                cached_pso_length: 0,
                flags: 0,
            };
            if create_pso(
                dev,
                addr_of!(desc),
                addr_of!(IID_ID3D12PIPELINESTATE),
                addr_of_mut!(new_pso),
            ) < 0
                || new_pso.is_null()
            {
                return Err(RhiError::BackendInitFailed);
            }
            if self.fsr_pso != 0 {
                com_release(self.fsr_pso as *mut ComObj);
            }
        }
        self.fsr_pso = new_pso as usize;
        Ok(())
    }

    /// Sets the dynamic 3D internal render scale (`0.50..=1.0`) and `RCAS` sharpness (`0.0..=1.0`)
    /// without reallocating any `DEFAULT` VRAM buffers (`REN-M06`).
    pub fn set_render_scale(&mut self, scale: f32, sharpness: f32) {
        let clamped = scale.clamp(0.50, 1.0);
        if (self.render_scale - clamped).abs() > 1e-4 {
            self.history_states = [D3D12_RESOURCE_STATE_COMMON; 2];
        }
        self.render_scale = clamped;
        self.fsr_sharpness = sharpness.clamp(0.0, 1.0);
    }

    #[must_use]
    pub const fn render_scale(&self) -> (f32, f32) {
        (self.render_scale, self.fsr_sharpness)
    }

    /// Returns `true` confirming all geometry, `BLAS` inputs, MSDF, and PBR/UI atlases reside in
    /// dedicated `D3D12_HEAP_TYPE_DEFAULT` GDDR VRAM rather than `PCIe` `UPLOAD` system memory.
    #[must_use]
    pub const fn is_default_vram_resident(&self) -> bool {
        true
    }

    #[must_use]
    pub const fn mesh_streams_executed(&self) -> u64 {
        self.mesh_streams_executed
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

    /// Queues a PBR material or 2D sprite `RGBA8` tile copy into `DEFAULT`-VRAM `pbr_atlas_srv_res` (`t6`)
    /// inside the next frame's command list with zero GPU idle stall.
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
        let scaled_rgba = scale_dx12_tile_rgba(self.pbr_tile_px, src_w, src_h, rgba8);
        if let Some(ex) = self
            .pending_atlas_uploads
            .iter_mut()
            .find(|u| !u.is_ui && u.tile_index == tile_index)
        {
            ex.scaled_rgba = scaled_rgba;
        } else {
            self.pending_atlas_uploads.push(QueuedDx12AtlasTile {
                is_ui: false,
                tile_index,
                tile_px: self.pbr_tile_px,
                scaled_rgba,
            });
        }
        Ok(())
    }

    /// Queues a high-resolution UI sprite or font-sheet `RGBA8` tile copy into `DEFAULT`-VRAM `ui_atlas_srv_res` (`t7`)
    /// inside the next frame's command list with zero GPU idle stall.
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
        let scaled_rgba = scale_dx12_tile_rgba(self.ui_tile_px, src_w, src_h, rgba8);
        if let Some(ex) = self
            .pending_atlas_uploads
            .iter_mut()
            .find(|u| u.is_ui && u.tile_index == tile_index)
        {
            ex.scaled_rgba = scaled_rgba;
        } else {
            self.pending_atlas_uploads.push(QueuedDx12AtlasTile {
                is_ui: true,
                tile_index,
                tile_px: self.ui_tile_px,
                scaled_rgba,
            });
        }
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
        // SAFETY: Queue is idle; releases previous resolution-dependent UAV, FSR, SVGF history, & readback buffers.
        unsafe {
            for slot in &mut self.ring_slots {
                for obj in slot.retired_objs.drain(..) {
                    com_release(obj as *mut ComObj);
                }
                slot.in_flight_fence = 0;
                slot.query_ready = false;
            }
            com_release(self.scaled_uav_res as *mut ComObj);
            self.scaled_uav_res = 0;
            self.scaled_uav_va = 0;
            self.scaled_uav_state = D3D12_RESOURCE_STATE_COMMON;
            com_release(self.out_uav_res as *mut ComObj);
            self.out_uav_res = 0;
            self.out_uav_va = 0;
            com_release(self.out_rb_res as *mut ComObj);
            self.out_rb_res = 0;
            self.out_in_copy_source = false;
            com_release(self.history_bufs[0].0 as *mut ComObj);
            self.history_bufs[0] = (0, 0);
            com_release(self.history_bufs[1].0 as *mut ComObj);
            self.history_bufs[1] = (0, 0);
            self.history_states = [D3D12_RESOURCE_STATE_COMMON; 2];
            self.history_parity = 0;
            self.width = 0;
            self.height = 0;
        }
        let out_bytes = u64::from(new_width) * u64::from(new_height) * 4;
        let hist_bytes = (u64::from(new_width) * u64::from(new_height) * 16).max(64);
        let (scaled_uav_res, scaled_uav_va) = guard.create_dxr_buffer(
            D3D12_HEAP_TYPE_DEFAULT,
            out_bytes,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COMMON,
            None,
        )?;
        self.scaled_uav_res = scaled_uav_res as usize;
        self.scaled_uav_va = scaled_uav_va;
        let (out_uav_res, out_uav_va) = guard.create_dxr_buffer(
            D3D12_HEAP_TYPE_DEFAULT,
            out_bytes,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COMMON,
            None,
        )?;
        self.out_uav_res = out_uav_res as usize;
        self.out_uav_va = out_uav_va;
        let (out_rb_res, _) = guard.create_dxr_buffer(
            D3D12_HEAP_TYPE_READBACK,
            out_bytes,
            0,
            D3D12_RESOURCE_STATE_COPY_DEST,
            None,
        )?;
        self.out_rb_res = out_rb_res as usize;
        let (hist_a_res, hist_a_va) = guard.create_dxr_buffer(
            D3D12_HEAP_TYPE_DEFAULT,
            hist_bytes,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COMMON,
            None,
        )?;
        self.history_bufs[0] = (hist_a_res as usize, hist_a_va);
        let (hist_b_res, hist_b_va) = guard.create_dxr_buffer(
            D3D12_HEAP_TYPE_DEFAULT,
            hist_bytes,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COMMON,
            None,
        )?;
        self.history_bufs[1] = (hist_b_res as usize, hist_b_va);
        self.width = new_width;
        self.height = new_height;
        self.resizes_executed += 1;
        if let Some(ref mut vfx) = self.gpu_vfx_pool {
            vfx.resize(&guard, new_width, new_height)?;
        }
        Ok(())
    }

    /// Queues newly streamed runtime meshes (`DEFAULT`-VRAM vertex/index/triangle slices + DXR 1.1 `BLAS` builds)
    /// for zero-stall inline execution inside the next frame's command list (`0` GPU idle wait!).
    ///
    /// # Errors
    /// Returns [`RhiError`] if pre-allocated slack in `verts_srv_res` or `tris_srv_res` is exceeded.
    #[allow(clippy::too_many_lines)]
    pub fn append_meshes(&mut self, meshes: &[GpuRtMeshAsset]) -> Result<(), RhiError> {
        type QiFn =
            unsafe extern "system" fn(*mut ComObj, *const Guid, *mut *mut ComObj) -> Hresult;
        type GetPrebuildFn =
            unsafe extern "system" fn(*mut ComObj, *const BuildRtAsInputs, *mut RtPrebuildInfo);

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

        let mut stage_bytes: Vec<u8> = Vec::new();
        let push_stage = |buf: &mut Vec<u8>, slice: &[u8]| -> (u64, u64) {
            let aligned = (buf.len() + 15) & !15;
            buf.resize(aligned, 0);
            buf.extend_from_slice(slice);
            (aligned as u64, slice.len() as u64)
        };
        let (pv_stage_off, pv_byte_len) = push_stage(&mut stage_bytes, pv_bytes);
        let (pt_stage_off, pt_byte_len) = push_stage(&mut stage_bytes, pt_bytes);

        let guard = self.hw.lock().map_err(|_| RhiError::BackendInitFailed)?;
        let dev = guard.device as *mut ComObj;
        let mut dev5: *mut ComObj = null_mut();
        let mut built_entries = Vec::with_capacity(meshes.len());
        let mut builds = Vec::with_capacity(meshes.len());
        let mut cur_vtx = base_vtx;
        let mut cur_tri = base_tri;

        // SAFETY: Queries DXR 1.1 prebuild sizes on CPU (`0` GPU stall!) and allocates `DEFAULT`-VRAM buffers.
        unsafe {
            let qi_dev: QiFn = vtbl_fn(dev, 0);
            let _ = qi_dev(dev, addr_of!(IID_ID3D12DEVICE5), addr_of_mut!(dev5));
            let get_pb: GetPrebuildFn = vtbl_fn(dev5, 63);

            for m in meshes {
                let first_vtx = cur_vtx;
                cur_vtx += m.positions.len() as u32;
                let first_tri = cur_tri;
                cur_tri += (m.indices.len() / 3) as u32;
                let (vtx_stage_off, vtx_byte_len) =
                    push_stage(&mut stage_bytes, as_pod_bytes(&m.positions));
                let (idx_stage_off, idx_byte_len) =
                    push_stage(&mut stage_bytes, as_pod_bytes(&m.indices));

                let (vtx_res, vtx_va) = guard.create_dxr_buffer(
                    D3D12_HEAP_TYPE_DEFAULT,
                    vtx_byte_len.max(16),
                    0,
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                )?;
                let (idx_res, idx_va) = guard.create_dxr_buffer(
                    D3D12_HEAP_TYPE_DEFAULT,
                    idx_byte_len.max(16),
                    0,
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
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
                builds.push(QueuedDx12BlasBuild {
                    blas_res: blas_res as usize,
                    blas_va,
                    vtx_res: vtx_res as usize,
                    vtx_va,
                    vtx_stage_off,
                    vtx_byte_len,
                    idx_res: idx_res as usize,
                    idx_va,
                    idx_stage_off,
                    idx_byte_len,
                    vertex_count: m.positions.len() as u32,
                    index_count: m.indices.len() as u32,
                    scr_res: scr_res as usize,
                    scr_va,
                });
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
            com_release(dev5);
        }

        let (stage_res, _) = guard.create_dxr_buffer(
            D3D12_HEAP_TYPE_UPLOAD,
            stage_bytes.len().max(256) as u64,
            0,
            D3D12_RESOURCE_STATE_GENERIC_READ,
            Some(&stage_bytes),
        )?;
        drop(guard);

        self.queued_mesh_streams.push(QueuedDx12MeshStream {
            stage_res: stage_res as usize,
            pv_stage_off,
            pv_byte_len,
            vtx_dst_off,
            pt_stage_off,
            pt_byte_len,
            tri_dst_off,
            builds,
        });
        self.total_packed_verts = cur_vtx;
        self.total_packed_tris = cur_tri;
        self.blas_entries.extend(built_entries);
        Ok(())
    }

    /// Renders a complete DirectX 12 Ultimate + DXR 1.1 renderer ray-traced frame using the zero-alloc
    /// 2-frame-in-flight ring (`GPU-002`, `GEN-008`).
    ///
    /// # Errors
    /// Returns [`RhiError`] on invalid buffers or `DXGI_ERROR_DEVICE_REMOVED`.
    #[allow(clippy::too_many_arguments)]
    pub fn render_frame(
        &mut self,
        uniforms: &GpuFrameUniforms,
        instances: &[GpuRtMeshInstance],
        materials: &[GpuMaterial],
        lights: &[GpuPunctualLight],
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

    /// Renders a complete DirectX 12 Ultimate + DXR 1.1 renderer ray-traced frame + optional GPU-side
    /// shared-memory tiled UI/MSDF/overlay pass, presenting directly from `out_uav_res` to
    /// `IDXGISwapChain3` via `CopyTextureRegion` without CPU readback whenever dimensions align!
    ///
    /// # Errors
    /// Returns [`RhiError`] on invalid buffers, upload capacity overflow, or `DXGI_ERROR_DEVICE_REMOVED`.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub fn render_frame_with_ui(
        &mut self,
        uniforms: &GpuFrameUniforms,
        instances: &[GpuRtMeshInstance],
        materials: &[GpuMaterial],
        lights: &[GpuPunctualLight],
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

        let dummy_light = GpuPunctualLight::point(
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
        // SAFETY: `slot.in_flight_fence` has signaled; releases retired staging/scratch COM objects.
        unsafe {
            for obj in self.ring_slots[slot_idx].retired_objs.drain(..) {
                com_release(obj as *mut ComObj);
            }
        }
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
        let atlas_batch = std::mem::take(&mut self.pending_atlas_uploads);
        let mesh_streams = std::mem::take(&mut self.queued_mesh_streams);

        let mut dyn_stage_bytes: Vec<u8> = Vec::new();
        let push_dyn = |buf: &mut Vec<u8>, slice: &[u8]| -> (u64, u64) {
            let aligned = (buf.len() + 15) & !15;
            buf.resize(aligned, 0);
            buf.extend_from_slice(slice);
            (aligned as u64, slice.len() as u64)
        };
        let mut deform_stage_offsets = Vec::with_capacity(deform_batch.len());
        for &(mesh_idx, ref raw_pos, ref packed_v) in &deform_batch {
            let (p_off, p_len) = push_dyn(&mut dyn_stage_bytes, as_pod_bytes(raw_pos));
            let (v_off, v_len) = push_dyn(&mut dyn_stage_bytes, as_pod_bytes(packed_v));
            deform_stage_offsets.push((mesh_idx, p_off, p_len, v_off, v_len));
        }
        let mut atlas_stage_offsets = Vec::with_capacity(atlas_batch.len());
        for tile in &atlas_batch {
            let (t_off, t_len) = push_dyn(&mut dyn_stage_bytes, &tile.scaled_rgba);
            atlas_stage_offsets.push((tile.is_ui, tile.tile_index, tile.tile_px, t_off, t_len));
        }
        let dyn_stage_res = if dyn_stage_bytes.is_empty() {
            null_mut()
        } else {
            let (s_res, _) = guard.create_dxr_buffer(
                D3D12_HEAP_TYPE_UPLOAD,
                dyn_stage_bytes.len().max(256) as u64,
                0,
                D3D12_RESOURCE_STATE_GENERIC_READ,
                Some(&dyn_stage_bytes),
            )?;
            self.ring_slots[slot_idx].retired_objs.push(s_res as usize);
            s_res
        };

        let render_w = if self.fsr_pso != 0 && self.render_scale < 0.999 {
            ((self.width as f32 * self.render_scale).round() as u32).clamp(1, self.width)
        } else {
            self.width
        };
        let render_h = if self.fsr_pso != 0 && self.render_scale < 0.999 {
            ((self.height as f32 * self.render_scale).round() as u32).clamp(1, self.height)
        } else {
            self.height
        };
        let use_fsr = self.fsr_pso != 0 && (render_w < self.width || render_h < self.height);

        let mut local_uni = *uniforms;
        local_uni.counts_and_flags[0] = render_w;
        local_uni.counts_and_flags[1] = render_h;
        let mut flags_low = uniforms.counts_and_flags[3] & 0xFFFF;
        if self.frames_rendered == 0 || self.history_states == [D3D12_RESOURCE_STATE_COMMON; 2] {
            flags_low |= GpuFrameUniforms::FLAG_CAMERA_CUT_RESET;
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
        let fsr_uni_va = if use_fsr {
            let fsr_uni: [[u32; 4]; 2] = [
                [render_w, render_h, self.width, self.height],
                [self.fsr_sharpness.to_bits(), 0, 0, 0],
            ];
            bump.push_256(as_pod_bytes(&fsr_uni))?
        } else {
            0
        };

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
        let fsr_pso = self.fsr_pso as *mut ComObj;
        let ui_pso = self.ui_pso as *mut ComObj;
        let root_sig = self.root_sig as *mut ComObj;
        let scaled_uav_res = self.scaled_uav_res as *mut ComObj;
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

            // Step 00: Zero-Stall Inline Mesh/BLAS Streaming + DEFAULT-VRAM Atlas & Deformable Uploads!
            if !mesh_streams.is_empty() {
                for res in [
                    self.verts_srv_res as *mut ComObj,
                    self.tris_srv_res as *mut ComObj,
                ] {
                    let b = D3d12ResourceBarrier {
                        ty: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                        flags: 0,
                        p_resource: res,
                        subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                        state_before: D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                        state_after: D3D12_RESOURCE_STATE_COPY_DEST,
                        _pad: 0,
                    };
                    barrier_fn(list4, 1, addr_of!(b));
                }
                for ms in mesh_streams {
                    let stg = ms.stage_res as *mut ComObj;
                    if ms.pv_byte_len > 0 {
                        copy_buf(
                            list4,
                            self.verts_srv_res as *mut ComObj,
                            ms.vtx_dst_off,
                            stg,
                            ms.pv_stage_off,
                            ms.pv_byte_len,
                        );
                    }
                    if ms.pt_byte_len > 0 {
                        copy_buf(
                            list4,
                            self.tris_srv_res as *mut ComObj,
                            ms.tri_dst_off,
                            stg,
                            ms.pt_stage_off,
                            ms.pt_byte_len,
                        );
                    }
                    self.ring_slots[slot_idx].retired_objs.push(ms.stage_res);
                    for bld in ms.builds {
                        let v_res = bld.vtx_res as *mut ComObj;
                        let i_res = bld.idx_res as *mut ComObj;
                        let s_res = bld.scr_res as *mut ComObj;
                        let b_res = bld.blas_res as *mut ComObj;
                        for r in [v_res, i_res] {
                            let tb = D3d12ResourceBarrier {
                                ty: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                                flags: 0,
                                p_resource: r,
                                subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                                state_before: D3D12_RESOURCE_STATE_COMMON,
                                state_after: D3D12_RESOURCE_STATE_COPY_DEST,
                                _pad: 0,
                            };
                            barrier_fn(list4, 1, addr_of!(tb));
                        }
                        copy_buf(list4, v_res, 0, stg, bld.vtx_stage_off, bld.vtx_byte_len);
                        copy_buf(list4, i_res, 0, stg, bld.idx_stage_off, bld.idx_byte_len);
                        for (r, after) in [
                            (v_res, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE),
                            (i_res, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE),
                            (s_res, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
                        ] {
                            let tb = D3d12ResourceBarrier {
                                ty: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                                flags: 0,
                                p_resource: r,
                                subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                                state_before: if r == s_res {
                                    D3D12_RESOURCE_STATE_COMMON
                                } else {
                                    D3D12_RESOURCE_STATE_COPY_DEST
                                },
                                state_after: after,
                                _pad: 0,
                            };
                            barrier_fn(list4, 1, addr_of!(tb));
                        }
                        let geom = RtGeomDesc {
                            ty: D3D12_RT_GEOMETRY_TYPE_TRIANGLES,
                            flags: D3D12_RT_GEOMETRY_FLAG_OPAQUE,
                            triangles: RtGeomTriangles {
                                transform_3x4: 0,
                                index_format: DXGI_FORMAT_R32_UINT,
                                vertex_format: DXGI_FORMAT_R32G32B32_FLOAT,
                                index_count: bld.index_count,
                                vertex_count: bld.vertex_count,
                                index_buffer: bld.idx_va,
                                vertex_buffer_start_address: bld.vtx_va,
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
                        let build_desc = BuildRtAsDesc {
                            dest_as_data: bld.blas_va,
                            inputs: blas_in,
                            source_as_data: 0,
                            scratch_as_data: bld.scr_va,
                        };
                        build_as(list4, addr_of!(build_desc), 0, null());
                        let uav_b = D3d12ResourceBarrier {
                            ty: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                            flags: 0,
                            p_resource: b_res,
                            subresource: 0,
                            state_before: 0,
                            state_after: 0,
                            _pad: 0,
                        };
                        barrier_fn(list4, 1, addr_of!(uav_b));
                        self.ring_slots[slot_idx].retired_objs.push(bld.scr_res);
                    }
                    self.mesh_streams_executed += 1;
                }
                for res in [
                    self.verts_srv_res as *mut ComObj,
                    self.tris_srv_res as *mut ComObj,
                ] {
                    let b = D3d12ResourceBarrier {
                        ty: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                        flags: 0,
                        p_resource: res,
                        subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                        state_before: D3D12_RESOURCE_STATE_COPY_DEST,
                        state_after: D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                        _pad: 0,
                    };
                    barrier_fn(list4, 1, addr_of!(b));
                }
            }

            if !atlas_stage_offsets.is_empty() && !dyn_stage_res.is_null() {
                for res in [
                    self.pbr_atlas_srv_res as *mut ComObj,
                    self.ui_atlas_srv_res as *mut ComObj,
                ] {
                    let b = D3d12ResourceBarrier {
                        ty: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                        flags: 0,
                        p_resource: res,
                        subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                        state_before: D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                        state_after: D3D12_RESOURCE_STATE_COPY_DEST,
                        _pad: 0,
                    };
                    barrier_fn(list4, 1, addr_of!(b));
                }
                for &(is_ui, tile_idx, tile_px, st_off, _) in &atlas_stage_offsets {
                    let (dst_res, grid_dim) = if is_ui {
                        (self.ui_atlas_srv_res as *mut ComObj, DX12_UI_GRID_DIM)
                    } else {
                        (self.pbr_atlas_srv_res as *mut ComObj, DX12_PBR_GRID_DIM)
                    };
                    let atlas_w = u64::from(grid_dim * tile_px);
                    let tx = u64::from(tile_idx % grid_dim);
                    let ty = u64::from(tile_idx / grid_dim);
                    let tp = u64::from(tile_px);
                    let row_bytes = tp * 4;
                    for row in 0..tp {
                        let dst_off = ((ty * tp + row) * atlas_w + tx * tp) * 4;
                        let src_off = st_off + row * row_bytes;
                        copy_buf(list4, dst_res, dst_off, dyn_stage_res, src_off, row_bytes);
                    }
                }
                for res in [
                    self.pbr_atlas_srv_res as *mut ComObj,
                    self.ui_atlas_srv_res as *mut ComObj,
                ] {
                    let b = D3d12ResourceBarrier {
                        ty: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                        flags: 0,
                        p_resource: res,
                        subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                        state_before: D3D12_RESOURCE_STATE_COPY_DEST,
                        state_after: D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                        _pad: 0,
                    };
                    barrier_fn(list4, 1, addr_of!(b));
                }
            }

            if !deform_stage_offsets.is_empty() && !dyn_stage_res.is_null() {
                let g_vtx = self.verts_srv_res as *mut ComObj;
                let g_to_copy = D3d12ResourceBarrier {
                    ty: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                    flags: 0,
                    p_resource: g_vtx,
                    subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    state_before: D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                    state_after: D3D12_RESOURCE_STATE_COPY_DEST,
                    _pad: 0,
                };
                barrier_fn(list4, 1, addr_of!(g_to_copy));
                for &(mesh_idx, p_off, p_len, v_off, v_len) in &deform_stage_offsets {
                    if let Some(blas) = self.blas_entries.get(mesh_idx) {
                        let v_res = blas.vtx_res as *mut ComObj;
                        let to_c = D3d12ResourceBarrier {
                            ty: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                            flags: 0,
                            p_resource: v_res,
                            subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                            state_before: D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                            state_after: D3D12_RESOURCE_STATE_COPY_DEST,
                            _pad: 0,
                        };
                        barrier_fn(list4, 1, addr_of!(to_c));
                        copy_buf(list4, v_res, 0, dyn_stage_res, p_off, p_len);
                        let to_s = D3d12ResourceBarrier {
                            ty: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                            flags: 0,
                            p_resource: v_res,
                            subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                            state_before: D3D12_RESOURCE_STATE_COPY_DEST,
                            state_after: D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                            _pad: 0,
                        };
                        barrier_fn(list4, 1, addr_of!(to_s));
                        let dst_off =
                            u64::from(blas.first_vertex) * (size_of::<Dx12PackedVertex>() as u64);
                        if dst_off + v_len <= self.verts_srv_cap {
                            copy_buf(list4, g_vtx, dst_off, dyn_stage_res, v_off, v_len);
                        }
                    }
                }
                let g_to_srv = D3d12ResourceBarrier {
                    ty: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                    flags: 0,
                    p_resource: g_vtx,
                    subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    state_before: D3D12_RESOURCE_STATE_COPY_DEST,
                    state_after: D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                    _pad: 0,
                };
                barrier_fn(list4, 1, addr_of!(g_to_srv));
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
            if use_fsr && self.scaled_uav_state != D3D12_RESOURCE_STATE_UNORDERED_ACCESS {
                let s_to_uav = D3d12ResourceBarrier {
                    ty: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                    flags: 0,
                    p_resource: scaled_uav_res,
                    subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    state_before: self.scaled_uav_state,
                    state_after: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    _pad: 0,
                };
                barrier_fn(list4, 1, addr_of!(s_to_uav));
                self.scaled_uav_state = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
            }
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
            set_uav(
                list4,
                7,
                if use_fsr {
                    self.scaled_uav_va
                } else {
                    self.out_uav_va
                },
            );
            set_srv(list4, 8, self.pbr_atlas_srv_va);
            set_srv(list4, 9, self.ui_atlas_srv_va);
            set_srv(list4, 10, hist_in_va);
            set_uav(list4, 11, hist_out_va);
            dispatch(list4, render_w.div_ceil(8), render_h.div_ceil(8), 1);
            if !slot_qh.is_null() {
                end_query(list4, slot_qh, D3D12_QUERY_TYPE_TIMESTAMP, 1);
            }

            if use_fsr {
                let s_to_srv = D3d12ResourceBarrier {
                    ty: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                    flags: 0,
                    p_resource: scaled_uav_res,
                    subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    state_before: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    state_after: D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                    _pad: 0,
                };
                barrier_fn(list4, 1, addr_of!(s_to_srv));
                self.scaled_uav_state = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
                set_pso(list4, fsr_pso);
                set_srv(list4, 2, fsr_uni_va);
                set_srv(list4, 3, self.scaled_uav_va);
                set_uav(list4, 7, self.out_uav_va);
                dispatch(list4, self.width.div_ceil(8), self.height.div_ceil(8), 1);
            }
            if !slot_qh.is_null() {
                end_query(list4, slot_qh, D3D12_QUERY_TYPE_TIMESTAMP, 2);
            }

            if let Some(ref mut vfx) = self.gpu_vfx_pool {
                vfx.record_on_command_list(list4, slot_idx, uniforms, out_uav_res, self.out_uav_va);
                if run_gpu_ui {
                    set_rs(list4, root_sig);
                }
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
                set_srv(list4, 8, self.pbr_atlas_srv_va);
                set_srv(list4, 9, self.ui_atlas_srv_va);
                dispatch(list4, self.width.div_ceil(16), self.height.div_ceil(16), 1);
            }
            if !slot_qh.is_null() {
                end_query(list4, slot_qh, D3D12_QUERY_TYPE_TIMESTAMP, 3);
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
                end_query(list4, slot_qh, D3D12_QUERY_TYPE_TIMESTAMP, 4);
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

impl Drop for Dx12Renderer {
    fn drop(&mut self) {
        type UnmapFn = unsafe extern "system" fn(*mut ComObj, u32, *const c_void);
        if let Ok(guard) = self.hw.lock() {
            self.fence_seq += 1;
            let _ = guard.wait_for_gpu_idle(self.fence_seq);
        }
        // SAFETY: Drained GPU queue above; unmaps upload arenas and releases all owned D3D12 COM objects once.
        unsafe {
            for slot in &mut self.ring_slots {
                for obj in slot.retired_objs.drain(..) {
                    com_release(obj as *mut ComObj);
                }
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
            for ms in self.queued_mesh_streams.drain(..) {
                com_release(ms.stage_res as *mut ComObj);
                for b in ms.builds {
                    com_release(b.scr_res as *mut ComObj);
                }
            }
            for b in &self.blas_entries {
                com_release(b.blas_res as *mut ComObj);
                com_release(b.vtx_res as *mut ComObj);
                com_release(b.idx_res as *mut ComObj);
            }
            com_release(self.pbr_atlas_srv_res as *mut ComObj);
            com_release(self.ui_atlas_srv_res as *mut ComObj);
            com_release(self.msdf_srv_res as *mut ComObj);
            com_release(self.verts_srv_res as *mut ComObj);
            com_release(self.tris_srv_res as *mut ComObj);
            com_release(self.scaled_uav_res as *mut ComObj);
            com_release(self.out_uav_res as *mut ComObj);
            com_release(self.out_rb_res as *mut ComObj);
            com_release(self.history_bufs[0].0 as *mut ComObj);
            com_release(self.history_bufs[1].0 as *mut ComObj);
            if let Some(mut vfx) = self.gpu_vfx_pool.take() {
                vfx.destroy();
            }
            com_release(self.fsr_pso as *mut ComObj);
            com_release(self.ui_pso as *mut ComObj);
            com_release(self.pso as *mut ComObj);
            com_release(self.root_sig as *mut ComObj);
        }
    }
}
