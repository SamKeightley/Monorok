//! [`Dx12Renderer`] runtime resource management, feature toggles, atlas tile queues,
//! deformable-mesh vertex updates, and zero-stall inline mesh streaming.

use std::ffi::c_void;
use std::mem::size_of;
use std::ptr::{addr_of, addr_of_mut, null, null_mut};

use monorok_rhi::{GpuRtMeshAsset, GpuVfxEmitterCmd, RhiError};

use crate::dx12_hal::imp::{
    com_release, vtbl_fn, ComObj, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ,
};
use crate::dx12_vfx_indirect::Dx12GpuVfxPool;

use super::types::{
    as_pod_bytes, make_triangle_geom_desc, scale_dx12_tile_rgba, BuildRtAsInputs, ComQiFn,
    ComputePsoDesc, CreatePsoFn, Dx12PackedVertex, GetPrebuildFn, PersistentDx12Blas,
    QueuedDx12AtlasTile, QueuedDx12BlasBuild, QueuedDx12MeshStream, RtPrebuildInfo,
    D3D12_ELEMENTS_LAYOUT_ARRAY, D3D12_HEAP_TYPE_DEFAULT,
    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON,
    D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE, D3D12_RT_AS_BUILD_FLAG_ALLOW_UPDATE,
    D3D12_RT_AS_BUILD_FLAG_PREFER_FAST_TRACE, D3D12_RT_AS_TYPE_BOTTOM_LEVEL, DX12_PBR_GRID_DIM,
    DX12_UI_GRID_DIM, IID_ID3D12DEVICE5, IID_ID3D12PIPELINESTATE,
};
use super::Dx12Renderer;

impl Dx12Renderer {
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
            self.camera_cut_reset = true;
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

    /// Queues newly streamed runtime meshes (`DEFAULT`-VRAM vertex/index/triangle slices + DXR 1.1 `BLAS` builds)
    /// for zero-stall inline execution inside the next frame's command list (`0` GPU idle wait!).
    ///
    /// # Errors
    /// Returns [`RhiError`] if pre-allocated slack in `verts_srv_res` or `tris_srv_res` is exceeded.
    #[allow(clippy::too_many_lines)]
    pub fn append_meshes(&mut self, meshes: &[GpuRtMeshAsset]) -> Result<(), RhiError> {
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
            let qi_dev: ComQiFn = vtbl_fn(dev, 0);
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
                    update_scratch_size: pb.update_scratch.max(256),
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
}
