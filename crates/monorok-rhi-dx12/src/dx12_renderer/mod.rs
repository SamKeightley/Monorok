//! Persistent DirectX 12 Ultimate + DXR 1.1 Zero-Alloc Ring renderer Ray-Tracing & Shared-Memory
//! Tiled GPU UI/MSDF Pipeline (`Dx12Renderer`, `shaders/dx12_rt.slang` +
//! `shaders/dx12_ui_composite.slang`, `SPEC.md GPU-002, REN-H02..REN-H06, GEN-008`).

mod bc7_array;
mod frame_passes;
mod resources;
mod types;

pub use bc7_array::Dx12Bc7MaterialArray;

use std::ffi::c_void;
use std::ptr::{addr_of, addr_of_mut, null, null_mut};
use std::sync::{Arc, Mutex};

use monorok_rhi::{
    GpuFrameTimings, GpuFrameUniforms, GpuMaterial, GpuPunctualLight, GpuRtMeshAsset,
    GpuRtMeshInstance, RhiError,
};

use crate::dx12_hal::imp::{
    com_release, load_dll_fn, vtbl_fn, ComObj, Dx12HardwareRuntime, D3D12_COMMAND_LIST_TYPE_DIRECT,
    D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_GENERIC_READ,
    DXGI_ERROR_DEVICE_REMOVED, DXGI_ERROR_DEVICE_RESET, DXGI_FORMAT_R8G8B8A8_UNORM,
    IID_ID3D12COMMAND_ALLOCATOR,
};
use crate::dx12_vfx_indirect::Dx12GpuVfxPool;

use types::{
    align_d3d12_row_pitch, as_pod_bytes, make_transition_barrier, make_triangle_geom_desc,
    make_uav_barrier, scale_dx12_tile_rgba, AllocResetFn, BarrierFn, BlobGetPtrFn, BlobGetSizeFn,
    BuildRtAsDesc, BuildRtAsFn, BuildRtAsInputs, ComQiFn, ComputePsoDesc, CopyBufFn, CreateAllocFn,
    CreatePsoFn, CreateQueryHeapFn, CreateRsFn, D3d12QueryHeapDesc, DeformBatchEntry,
    Dx12InstanceMeta, Dx12PackedVertex, Dx12RingSlot, EndQueryFn, ExecListsFn, GetPrebuildFn,
    GetTsFreqFn, ListCloseFn, ListResetFn, MapFn, PersistentDx12Blas, QueuedDx12AtlasTile,
    QueuedDx12MeshStream, RootDescriptor, RootParamUnion, RootParameter, RootSignatureDesc,
    RtInstanceDesc, RtPrebuildInfo, SerializeRsFn, UnmapFn, D3D12_ELEMENTS_LAYOUT_ARRAY,
    D3D12_HEAP_TYPE_DEFAULT, D3D12_HEAP_TYPE_READBACK, D3D12_QUERY_HEAP_TYPE_TIMESTAMP,
    D3D12_QUERY_TYPE_TIMESTAMP, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
    D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
    D3D12_RT_AS_BUILD_FLAG_ALLOW_UPDATE, D3D12_RT_AS_BUILD_FLAG_PREFER_FAST_TRACE,
    D3D12_RT_AS_TYPE_BOTTOM_LEVEL, D3D12_RT_AS_TYPE_TOP_LEVEL, DX12_FRAMES_IN_FLIGHT,
    DX12_PASS_TIMESTAMP_COUNT, DX12_PBR_GRID_DIM, DX12_UI_GRID_DIM, IID_ID3D12DEVICE5,
    IID_ID3D12GRAPHICS_COMMAND_LIST4, IID_ID3D12PIPELINESTATE, IID_ID3D12QUERYHEAP,
    IID_ID3D12ROOTSIGNATURE, MAX_DX12_INSTANCES,
};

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
    pending_deform_updates: Vec<DeformBatchEntry>,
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
    out_pitched_res: usize,
    out_pitched_state: u32,
    out_rb_res: usize,
    out_in_copy_source: bool,
    history_bufs: [(usize, u64); 2],
    history_states: [u32; 2],
    camera_cut_reset: bool,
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

        // SAFETY: Serializes 12-slot root signature, compiles RT & optional UI DXIL PSOs, and queries DXR 1.1 COM interfaces.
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

            let qi_dev: ComQiFn = vtbl_fn(dev, 0);
            let qi_lst: ComQiFn = vtbl_fn(list, 0);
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
                let b = make_transition_barrier(res, D3D12_RESOURCE_STATE_COMMON, state_after);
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
                let b = make_transition_barrier(
                    res,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                );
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
                for res in [vtx_res, idx_res] {
                    let b = make_transition_barrier(
                        res,
                        D3D12_RESOURCE_STATE_COMMON,
                        D3D12_RESOURCE_STATE_COPY_DEST,
                    );
                    barrier_fn(list4, 1, addr_of!(b));
                }
                copy_buf(list4, vtx_res, 0, init_stage_res, v_off, v_len);
                copy_buf(list4, idx_res, 0, init_stage_res, i_off, i_len);
                for res in [vtx_res, idx_res] {
                    let b = make_transition_barrier(
                        res,
                        D3D12_RESOURCE_STATE_COPY_DEST,
                        D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                    );
                    barrier_fn(list4, 1, addr_of!(b));
                }

                let geom = make_triangle_geom_desc(
                    m.positions.len() as u32,
                    m.indices.len() as u32,
                    vtx_va,
                    idx_va,
                );
                let blas_in = BuildRtAsInputs {
                    ty: D3D12_RT_AS_TYPE_BOTTOM_LEVEL,
                    flags: D3D12_RT_AS_BUILD_FLAG_PREFER_FAST_TRACE
                        | D3D12_RT_AS_BUILD_FLAG_ALLOW_UPDATE,
                    num_descs: 1,
                    descs_layout: D3D12_ELEMENTS_LAYOUT_ARRAY,
                    descs_ptr_or_gpu_va: addr_of!(geom) as u64,
                };
                let mut pb = RtPrebuildInfo::default();
                get_pb(dev5, addr_of!(blas_in), addr_of_mut!(pb));
                max_blas_scratch = max_blas_scratch
                    .max(pb.build_scratch)
                    .max(pb.update_scratch);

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

                let to_uav = make_transition_barrier(
                    scr_res,
                    D3D12_RESOURCE_STATE_COMMON,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                );
                barrier_fn(list4, 1, addr_of!(to_uav));

                let build_desc = BuildRtAsDesc {
                    dest_as_data: blas_va,
                    inputs: blas_in,
                    source_as_data: 0,
                    scratch_as_data: scr_va,
                };
                build_as(list4, addr_of!(build_desc), 0, null());

                let uav_b = make_uav_barrier(blas_res);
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
                    update_scratch_size: pb.update_scratch.max(256),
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
                let tlas_scr_cap = tlas_pb.build_scratch.max(max_blas_scratch).max(4096);
                let (tlas_scr_res, tlas_scr_va) = guard.create_dxr_buffer(
                    D3D12_HEAP_TYPE_DEFAULT,
                    tlas_scr_cap,
                    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                )?;
                let scr_to_uav = make_transition_barrier(
                    tlas_scr_res,
                    D3D12_RESOURCE_STATE_COMMON,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                );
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
                    dyn_stage_res: 0,
                    dyn_stage_mapped: 0,
                    dyn_stage_cap: 0,
                    tlas_res: tlas_res as usize,
                    tlas_va,
                    tlas_scr_res: tlas_scr_res as usize,
                    tlas_scr_va,
                    tlas_scr_cap,
                    tlas_scr_needs_uav_transition: false,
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
        let row_pitch = align_d3d12_row_pitch(width);
        let out_pitched_res = if row_pitch == width * 4 {
            0
        } else {
            let (p_res, _) = guard.create_dxr_buffer(
                D3D12_HEAP_TYPE_DEFAULT,
                u64::from(row_pitch) * u64::from(height),
                0,
                D3D12_RESOURCE_STATE_COMMON,
                None,
            )?;
            p_res as usize
        };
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
            out_pitched_res,
            out_pitched_state: D3D12_RESOURCE_STATE_COMMON,
            out_rb_res: out_rb_res as usize,
            out_in_copy_source: false,
            history_bufs: [
                (hist_a_res as usize, hist_a_va),
                (hist_b_res as usize, hist_b_va),
            ],
            history_states: [D3D12_RESOURCE_STATE_COMMON; 2],
            camera_cut_reset: true,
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

    /// Resizes resolution-dependent `out_uav_res` and `out_rb_res` buffers in place without
    /// rebuilding any DXR 1.1 `BLAS`es, compute PSOs, or upload/TLAS ring slots.
    ///
    /// # Errors
    /// Returns [`RhiError`] if dimensions are zero or VRAM reallocation fails.
    #[allow(clippy::too_many_lines)]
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
            com_release(self.out_pitched_res as *mut ComObj);
            self.out_pitched_res = 0;
            self.out_pitched_state = D3D12_RESOURCE_STATE_COMMON;
            com_release(self.out_rb_res as *mut ComObj);
            self.out_rb_res = 0;
            self.out_in_copy_source = false;
            com_release(self.history_bufs[0].0 as *mut ComObj);
            self.history_bufs[0] = (0, 0);
            com_release(self.history_bufs[1].0 as *mut ComObj);
            self.history_bufs[1] = (0, 0);
            self.history_states = [D3D12_RESOURCE_STATE_COMMON; 2];
            self.camera_cut_reset = true;
            self.history_parity = 0;
            self.width = 0;
            self.height = 0;
        }
        let out_bytes = u64::from(new_width) * u64::from(new_height) * 4;
        let row_pitch = align_d3d12_row_pitch(new_width);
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
        if row_pitch != new_width * 4 {
            let (p_res, _) = guard.create_dxr_buffer(
                D3D12_HEAP_TYPE_DEFAULT,
                u64::from(row_pitch) * u64::from(new_height),
                0,
                D3D12_RESOURCE_STATE_COMMON,
                None,
            )?;
            self.out_pitched_res = p_res as usize;
        }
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
    #[allow(clippy::too_many_arguments)]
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
        if instances.is_empty() || materials.is_empty() {
            return Err(RhiError::InvalidDescriptorSlot);
        }

        self.pack_dx12_instances_scratch(instances, (materials.len() - 1) as u32);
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
        let hw = Arc::clone(&self.hw);
        let mut guard = hw.lock().map_err(|_| RhiError::BackendInitFailed)?;
        let mut uploads = self.sync_dx12_frame_slot_and_scene(&guard, slot_idx)?;
        let args =
            self.upload_dx12_frame_ring_constants(slot_idx, uniforms, materials, lights_slice, ui)?;

        let can_direct_gpu_present = present_to_swapchain
            && guard.swapchain != 0
            && self.width == guard.swapchain_width
            && self.height == guard.swapchain_height
            && guard.swapchain_format == DXGI_FORMAT_R8G8B8A8_UNORM
            && ((self.width * 4) % 256 == 0 || self.out_pitched_res != 0);
        let fallback_cpu_present =
            present_to_swapchain && guard.swapchain != 0 && !can_direct_gpu_present;
        let need_readback_copy = readback_rgba || fallback_cpu_present;

        let list = guard.command_list as *mut ComObj;
        let slot_alloc = self.ring_slots[slot_idx].cmd_alloc as *mut ComObj;
        let pso = self.pso as *mut ComObj;
        let slot_qh = self.ring_slots[slot_idx].query_heap as *mut ComObj;
        let mut list4: *mut ComObj = null_mut();

        // SAFETY: Queries `ID3D12GraphicsCommandList4`, resets the idle ring slot's allocator &
        // command list, records all RT/FSR/VFX/UI/present passes in one command list, submits,
        // presents when direct swapchain copy is active, and releases `list4`.
        let present_hr = unsafe {
            let qi_lst: ComQiFn = vtbl_fn(list, 0);
            let _ = qi_lst(
                list,
                addr_of!(IID_ID3D12GRAPHICS_COMMAND_LIST4),
                addr_of_mut!(list4),
            );
            let ar: AllocResetFn = vtbl_fn(slot_alloc, 8);
            let _ = ar(slot_alloc);
            let lr: ListResetFn = vtbl_fn(list4, 10);
            let _ = lr(list4, slot_alloc, pso);
            if !slot_qh.is_null() {
                let end_query: EndQueryFn = vtbl_fn(list4, 53);
                end_query(list4, slot_qh, D3D12_QUERY_TYPE_TIMESTAMP, 0);
            }
            self.record_dx12_rt_and_post_passes(list4, &args, &mut uploads, uniforms);
            let hr = self.record_dx12_ui_and_present(
                list4,
                &guard,
                &args,
                can_direct_gpu_present,
                need_readback_copy,
            );
            com_release(list4);
            hr
        };

        if present_hr == DXGI_ERROR_DEVICE_REMOVED || present_hr == DXGI_ERROR_DEVICE_RESET {
            return Err(RhiError::DeviceLost);
        }

        let rgba_out = self.finish_dx12_frame_sync_and_readback(
            &mut guard,
            slot_idx,
            need_readback_copy,
            fallback_cpu_present,
            readback_rgba,
        )?;
        drop(guard);

        self.camera_cut_reset = false;
        self.history_parity ^= 1;
        self.frames_rendered += 1;
        Ok(rgba_out)
    }
}

impl Drop for Dx12Renderer {
    fn drop(&mut self) {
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
                if slot.dyn_stage_mapped != 0 && slot.dyn_stage_res != 0 {
                    let unmap_f: UnmapFn = vtbl_fn(slot.dyn_stage_res as *mut ComObj, 9);
                    unmap_f(slot.dyn_stage_res as *mut ComObj, 0, null());
                }
                com_release(slot.dyn_stage_res as *mut ComObj);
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
            com_release(self.out_pitched_res as *mut ComObj);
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
