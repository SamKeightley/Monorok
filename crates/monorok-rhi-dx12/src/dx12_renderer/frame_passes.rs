//! [`Dx12Renderer`] per-frame preparation, ring-slot constant uploads, command-list pass
//! recording (mesh streams, atlases, deformable BLAS rebuilds, DXR 1.1 RT, FSR 1.0, VFX, UI,
//! direct VRAM swapchain copy), and fence synchronization / readback.

use std::ffi::c_void;
use std::mem::size_of;
use std::ptr::{addr_of, addr_of_mut, copy_nonoverlapping, null, null_mut};

use monorok_rhi::{
    GpuFrameTimings, GpuFrameUniforms, GpuMaterial, GpuPunctualLight, GpuRtMeshInstance, RhiError,
};

use crate::dx12_hal::imp::{
    com_release, vtbl_fn, ComObj, D3d12CopyLocationUnion, D3d12PlacedSubresourceFootprint,
    D3d12TextureCopyLocation, Dx12HardwareRuntime, Hresult, D3D12_HEAP_TYPE_UPLOAD,
    D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_GENERIC_READ,
    D3D12_RESOURCE_STATE_PRESENT, DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_PRESENT_ALLOW_TEARING,
    IID_ID3D12RESOURCE, IID_IDXGISWAPCHAIN3,
};

use super::types::{
    align_d3d12_row_pitch, as_pod_bytes, inverse_transpose_3x3, make_transition_barrier,
    make_triangle_geom_desc, make_uav_barrier, BarrierFn, BuildRtAsDesc, BuildRtAsFn,
    BuildRtAsInputs, ComQiFn, CopyBufFn, CopyTexFn, DeformBatchEntry, DispatchFn,
    Dx12FrameDispatchArgs, Dx12InstanceMeta, Dx12PackedVertex, Dx12PendingFrameUploads, EndQueryFn,
    ExecListsFn, GetBackIdxFn, GetBufferFn, GpuDx12UiUniforms, ListCloseFn, MapFn, PresentFn,
    QueuedDx12BlasBuild, QueuedDx12MeshStream, ResolveQueryFn, RtInstanceDesc, SetPsoFn,
    SetRootGpuVaFn, SetRootSigFn, UnmapFn, UploadBump, D3D12_ELEMENTS_LAYOUT_ARRAY,
    D3D12_HEAP_TYPE_DEFAULT, D3D12_QUERY_TYPE_TIMESTAMP,
    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON,
    D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
    D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RT_AS_BUILD_FLAG_ALLOW_UPDATE,
    D3D12_RT_AS_BUILD_FLAG_PERFORM_UPDATE, D3D12_RT_AS_BUILD_FLAG_PREFER_FAST_TRACE,
    D3D12_RT_AS_TYPE_BOTTOM_LEVEL, D3D12_RT_AS_TYPE_TOP_LEVEL, DX12_PASS_TIMESTAMP_COUNT,
    DX12_PBR_GRID_DIM, DX12_UI_GRID_DIM, MAX_DX12_INSTANCES,
};
use super::{Dx12Renderer, Dx12UiCompositeDesc};

impl Dx12Renderer {
    fn resolve_query_rb(query_rb_res: usize, freq_hz: u64) -> Option<GpuFrameTimings> {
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

    pub(super) fn pack_dx12_instances_scratch(
        &mut self,
        instances: &[GpuRtMeshInstance],
        max_mat: u32,
    ) {
        let capped_instances = &instances[..instances.len().min(MAX_DX12_INSTANCES)];
        self.rt_insts_scratch.clear();
        self.metas_scratch.clear();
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
    }

    #[allow(clippy::too_many_lines)]
    pub(super) fn sync_dx12_frame_slot_and_scene(
        &mut self,
        guard: &Dx12HardwareRuntime,
        slot_idx: usize,
    ) -> Result<Dx12PendingFrameUploads, RhiError> {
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
        // Reuse a persistent persistently-mapped per-slot upload ring buffer instead of calling
        // `CreateCommittedResource` on every frame that updates deformable meshes or atlas tiles.
        let dyn_stage_res = if dyn_stage_bytes.is_empty() {
            null_mut()
        } else {
            let slot = &mut self.ring_slots[slot_idx];
            let needed = dyn_stage_bytes.len().max(256);
            if needed > slot.dyn_stage_cap {
                let new_cap = needed.next_power_of_two().max(256 * 1024);
                let (s_res, _) = guard.create_dxr_buffer(
                    D3D12_HEAP_TYPE_UPLOAD,
                    new_cap as u64,
                    0,
                    D3D12_RESOURCE_STATE_GENERIC_READ,
                    None,
                )?;
                let mut mapped_ptr: *mut c_void = null_mut();
                // SAFETY: Slot fence has completed; maps replacement persistent staging buffer and
                // unmaps/releases any prior idle buffer.
                unsafe {
                    let map_fn: MapFn = vtbl_fn(s_res, 8);
                    if map_fn(s_res, 0, null(), addr_of_mut!(mapped_ptr)) < 0
                        || mapped_ptr.is_null()
                    {
                        com_release(s_res);
                        return Err(RhiError::OutOfDeviceMemory);
                    }
                    if slot.dyn_stage_mapped != 0 && slot.dyn_stage_res != 0 {
                        let unmap_fn: UnmapFn = vtbl_fn(slot.dyn_stage_res as *mut ComObj, 9);
                        unmap_fn(slot.dyn_stage_res as *mut ComObj, 0, null());
                    }
                    com_release(slot.dyn_stage_res as *mut ComObj);
                }
                slot.dyn_stage_res = s_res as usize;
                slot.dyn_stage_mapped = mapped_ptr as usize;
                slot.dyn_stage_cap = new_cap;
            }
            // SAFETY: `slot.in_flight_fence` has completed and `dyn_stage_bytes.len() <= slot.dyn_stage_cap`.
            unsafe {
                copy_nonoverlapping(
                    dyn_stage_bytes.as_ptr(),
                    slot.dyn_stage_mapped as *mut u8,
                    dyn_stage_bytes.len(),
                );
            }
            slot.dyn_stage_res as *mut ComObj
        };

        // Ensure per-slot RT scratch capacity is >= combined 256B-aligned deformable BLAS update
        // scratch so all deformable updates can execute in parallel with a single UAV barrier.
        if !deform_batch.is_empty() {
            let mut total_deform_scratch = 0u64;
            for &(mesh_idx, _, _) in &deform_batch {
                if let Some(blas) = self.blas_entries.get(mesh_idx) {
                    let req = blas.update_scratch_size.max(256);
                    let aligned = (req + 255) & !255;
                    total_deform_scratch = total_deform_scratch.saturating_add(aligned);
                }
            }
            let slot = &mut self.ring_slots[slot_idx];
            if total_deform_scratch > slot.tlas_scr_cap {
                let new_cap = total_deform_scratch.next_power_of_two().max(65_536);
                let (new_scr_res, new_scr_va) = guard.create_dxr_buffer(
                    D3D12_HEAP_TYPE_DEFAULT,
                    new_cap,
                    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                )?;
                // SAFETY: `slot.in_flight_fence` has completed; safe to release old idle scratch.
                unsafe {
                    com_release(slot.tlas_scr_res as *mut ComObj);
                }
                slot.tlas_scr_res = new_scr_res as usize;
                slot.tlas_scr_va = new_scr_va;
                slot.tlas_scr_cap = new_cap;
                slot.tlas_scr_needs_uav_transition = true;
            }
        }

        Ok(Dx12PendingFrameUploads {
            deform_batch,
            deform_stage_offsets,
            atlas_stage_offsets,
            mesh_streams,
            dyn_stage_res,
        })
    }

    pub(super) fn upload_dx12_frame_ring_constants(
        &self,
        slot_idx: usize,
        uniforms: &GpuFrameUniforms,
        materials: &[GpuMaterial],
        lights_slice: &[GpuPunctualLight],
        ui: Option<&Dx12UiCompositeDesc<'_>>,
    ) -> Result<Dx12FrameDispatchArgs, RhiError> {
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
        if self.frames_rendered == 0 || self.camera_cut_reset {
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

        let (run_gpu_ui, ui_cbv_va, ui_q_va, ui_g_va, ui_ov_va) =
            self.upload_dx12_ui_ring_constants(&mut bump, ui)?;

        let hist_in_idx = self.history_parity & 1;
        Ok(Dx12FrameDispatchArgs {
            slot_idx,
            render_w,
            render_h,
            use_fsr,
            cbv_va,
            inst_va,
            meta_va,
            mat_va,
            lgt_va,
            fsr_uni_va,
            run_gpu_ui,
            ui_cbv_va,
            ui_q_va,
            ui_g_va,
            ui_ov_va,
            hist_in_idx,
            hist_out_idx: hist_in_idx ^ 1,
        })
    }

    fn upload_dx12_ui_ring_constants(
        &self,
        bump: &mut UploadBump,
        ui: Option<&Dx12UiCompositeDesc<'_>>,
    ) -> Result<(bool, u64, u64, u64, u64), RhiError> {
        let Some(ui_desc) = ui.filter(|_| self.ui_pso != 0) else {
            return Ok((false, 0, 0, 0, 0));
        };
        let ov_ok = ui_desc.overlay_width > 0
            && ui_desc.overlay_height > 0
            && ui_desc.overlay_rgba8.len()
                >= (ui_desc.overlay_width as usize) * (ui_desc.overlay_height as usize) * 4;
        if ui_desc.ui_quad_count == 0 && ui_desc.ui_glyph_count == 0 && !ov_ok {
            return Ok((false, 0, 0, 0, 0));
        }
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
        let ui_cbv_va = bump.push_256(as_pod_bytes(std::slice::from_ref(&ui_uni)))?;
        let ui_q_va = bump.push_256(if ui_desc.ui_quads_bytes.is_empty() {
            &[0u8; 64]
        } else {
            ui_desc.ui_quads_bytes
        })?;
        let ui_g_va = bump.push_256(if ui_desc.ui_glyphs_bytes.is_empty() {
            &[0u8; 64]
        } else {
            ui_desc.ui_glyphs_bytes
        })?;
        let ui_ov_va = bump.push_256(if ov_ok {
            ui_desc.overlay_rgba8
        } else {
            &[0u8; 16]
        })?;
        Ok((true, ui_cbv_va, ui_q_va, ui_g_va, ui_ov_va))
    }

    /// # Safety
    /// `list4` must be an open `ID3D12GraphicsCommandList4` and `stg` a valid upload staging buffer.
    unsafe fn record_dx12_single_blas_stream_build(
        list4: *mut ComObj,
        stg: *mut ComObj,
        bld: &QueuedDx12BlasBuild,
    ) {
        // SAFETY: Caller guarantees `list4` is open and all handles in `bld` and `stg` are live.
        unsafe {
            let barrier_fn: BarrierFn = vtbl_fn(list4, 26);
            let copy_buf: CopyBufFn = vtbl_fn(list4, 15);
            let build_as: BuildRtAsFn = vtbl_fn(list4, 72);
            let v_res = bld.vtx_res as *mut ComObj;
            let i_res = bld.idx_res as *mut ComObj;
            let s_res = bld.scr_res as *mut ComObj;
            let b_res = bld.blas_res as *mut ComObj;
            for r in [v_res, i_res] {
                let tb = make_transition_barrier(
                    r,
                    D3D12_RESOURCE_STATE_COMMON,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                );
                barrier_fn(list4, 1, addr_of!(tb));
            }
            copy_buf(list4, v_res, 0, stg, bld.vtx_stage_off, bld.vtx_byte_len);
            copy_buf(list4, i_res, 0, stg, bld.idx_stage_off, bld.idx_byte_len);
            for (r, before, after) in [
                (
                    v_res,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                ),
                (
                    i_res,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                ),
                (
                    s_res,
                    D3D12_RESOURCE_STATE_COMMON,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                ),
            ] {
                let tb = make_transition_barrier(r, before, after);
                barrier_fn(list4, 1, addr_of!(tb));
            }
            let geom =
                make_triangle_geom_desc(bld.vertex_count, bld.index_count, bld.vtx_va, bld.idx_va);
            let blas_in = BuildRtAsInputs {
                ty: D3D12_RT_AS_TYPE_BOTTOM_LEVEL,
                flags: D3D12_RT_AS_BUILD_FLAG_PREFER_FAST_TRACE
                    | D3D12_RT_AS_BUILD_FLAG_ALLOW_UPDATE,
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
            let uav_b = make_uav_barrier(b_res);
            barrier_fn(list4, 1, addr_of!(uav_b));
        }
    }

    /// # Safety
    /// `list4` must be a valid open `ID3D12GraphicsCommandList4` reset for `slot_idx`.
    unsafe fn record_dx12_mesh_streams(
        &mut self,
        list4: *mut ComObj,
        slot_idx: usize,
        mesh_streams: Vec<QueuedDx12MeshStream>,
    ) {
        if mesh_streams.is_empty() {
            return;
        }
        // SAFETY: Caller guarantees `list4` is an open `ID3D12GraphicsCommandList4` and all queued
        // staging/VRAM buffers remain alive until `slot_idx`'s fence completes.
        unsafe {
            let barrier_fn: BarrierFn = vtbl_fn(list4, 26);
            let copy_buf: CopyBufFn = vtbl_fn(list4, 15);
            for res in [
                self.verts_srv_res as *mut ComObj,
                self.tris_srv_res as *mut ComObj,
            ] {
                let b = make_transition_barrier(
                    res,
                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                );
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
                    Self::record_dx12_single_blas_stream_build(list4, stg, &bld);
                    self.ring_slots[slot_idx].retired_objs.push(bld.scr_res);
                }
                self.mesh_streams_executed += 1;
            }
            for res in [
                self.verts_srv_res as *mut ComObj,
                self.tris_srv_res as *mut ComObj,
            ] {
                let b = make_transition_barrier(
                    res,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                );
                barrier_fn(list4, 1, addr_of!(b));
            }
        }
    }

    /// # Safety
    /// `list4` must be a valid open `ID3D12GraphicsCommandList4` and `dyn_stage_res` must be valid
    /// whenever `atlas_stage_offsets` is non-empty.
    unsafe fn record_dx12_atlas_uploads(
        &self,
        list4: *mut ComObj,
        dyn_stage_res: *mut ComObj,
        atlas_stage_offsets: &[(bool, u32, u32, u64, u64)],
    ) {
        if atlas_stage_offsets.is_empty() || dyn_stage_res.is_null() {
            return;
        }
        // SAFETY: Caller guarantees `list4` is open and `dyn_stage_res` covers all staged tile spans.
        unsafe {
            let barrier_fn: BarrierFn = vtbl_fn(list4, 26);
            let copy_buf: CopyBufFn = vtbl_fn(list4, 15);
            for res in [
                self.pbr_atlas_srv_res as *mut ComObj,
                self.ui_atlas_srv_res as *mut ComObj,
            ] {
                let b = make_transition_barrier(
                    res,
                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                );
                barrier_fn(list4, 1, addr_of!(b));
            }
            for &(is_ui, tile_idx, tile_px, st_off, _) in atlas_stage_offsets {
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
                let b = make_transition_barrier(
                    res,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                );
                barrier_fn(list4, 1, addr_of!(b));
            }
        }
    }

    /// # Safety
    /// `list4` must be a valid open `ID3D12GraphicsCommandList4` and `dyn_stage_res` must be valid
    /// whenever `deform_stage_offsets` is non-empty.
    unsafe fn record_dx12_deform_vertex_copies(
        &self,
        list4: *mut ComObj,
        dyn_stage_res: *mut ComObj,
        deform_stage_offsets: &[(usize, u64, u64, u64, u64)],
    ) {
        if deform_stage_offsets.is_empty() || dyn_stage_res.is_null() {
            return;
        }
        // SAFETY: Caller guarantees `list4` is open and `dyn_stage_res` holds valid deformed spans.
        unsafe {
            let barrier_fn: BarrierFn = vtbl_fn(list4, 26);
            let copy_buf: CopyBufFn = vtbl_fn(list4, 15);
            let g_vtx = self.verts_srv_res as *mut ComObj;
            let mut to_copy = Vec::with_capacity(deform_stage_offsets.len() + 1);
            to_copy.push(make_transition_barrier(
                g_vtx,
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                D3D12_RESOURCE_STATE_COPY_DEST,
            ));
            for &(mesh_idx, _, _, _, _) in deform_stage_offsets {
                if let Some(blas) = self.blas_entries.get(mesh_idx) {
                    to_copy.push(make_transition_barrier(
                        blas.vtx_res as *mut ComObj,
                        D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                        D3D12_RESOURCE_STATE_COPY_DEST,
                    ));
                }
            }
            barrier_fn(list4, to_copy.len() as u32, to_copy.as_ptr());

            for &(mesh_idx, p_off, p_len, v_off, v_len) in deform_stage_offsets {
                if let Some(blas) = self.blas_entries.get(mesh_idx) {
                    copy_buf(
                        list4,
                        blas.vtx_res as *mut ComObj,
                        0,
                        dyn_stage_res,
                        p_off,
                        p_len,
                    );
                    let dst_off =
                        u64::from(blas.first_vertex) * (size_of::<Dx12PackedVertex>() as u64);
                    if dst_off + v_len <= self.verts_srv_cap {
                        copy_buf(list4, g_vtx, dst_off, dyn_stage_res, v_off, v_len);
                    }
                }
            }

            let mut to_srv = Vec::with_capacity(deform_stage_offsets.len() + 1);
            to_srv.push(make_transition_barrier(
                g_vtx,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            ));
            for &(mesh_idx, _, _, _, _) in deform_stage_offsets {
                if let Some(blas) = self.blas_entries.get(mesh_idx) {
                    to_srv.push(make_transition_barrier(
                        blas.vtx_res as *mut ComObj,
                        D3D12_RESOURCE_STATE_COPY_DEST,
                        D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                    ));
                }
            }
            barrier_fn(list4, to_srv.len() as u32, to_srv.as_ptr());
        }
    }

    /// # Safety
    /// `list4` must be a valid open `ID3D12GraphicsCommandList4` and `slot_idx` must be an idle slot.
    unsafe fn record_dx12_deform_blas_rebuilds(
        &mut self,
        list4: *mut ComObj,
        slot_idx: usize,
        deform_batch: &[DeformBatchEntry],
    ) {
        if self.ring_slots[slot_idx].tlas_scr_needs_uav_transition {
            let tlas_scr_res = self.ring_slots[slot_idx].tlas_scr_res as *mut ComObj;
            // SAFETY: Transitions freshly grown scratch buffer from `COMMON` to `UNORDERED_ACCESS`.
            unsafe {
                let barrier_fn: BarrierFn = vtbl_fn(list4, 26);
                let b = make_transition_barrier(
                    tlas_scr_res,
                    D3D12_RESOURCE_STATE_COMMON,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                );
                barrier_fn(list4, 1, addr_of!(b));
            }
            self.ring_slots[slot_idx].tlas_scr_needs_uav_transition = false;
        }
        if deform_batch.is_empty() {
            return;
        }
        let tlas_scr_va = self.ring_slots[slot_idx].tlas_scr_va;
        let tlas_scr_cap = self.ring_slots[slot_idx].tlas_scr_cap;
        // SAFETY: Caller guarantees `list4` is open and `tlas_scr_res` is in `UNORDERED_ACCESS`
        // with capacity `>=` combined 256B-aligned deformable update scratch.
        unsafe {
            let barrier_fn: BarrierFn = vtbl_fn(list4, 26);
            let build_as: BuildRtAsFn = vtbl_fn(list4, 72);
            let mut scr_cursor = 0u64;
            let mut any_updated = false;
            for &(mesh_idx, _, _) in deform_batch {
                if let Some(blas) = self.blas_entries.get(mesh_idx) {
                    let req = blas.update_scratch_size.max(256);
                    let aligned = (req + 255) & !255;
                    if scr_cursor + aligned > tlas_scr_cap {
                        // Safety fallback barrier if a single batch ever wraps scratch.
                        let uav_all = make_uav_barrier(null_mut());
                        barrier_fn(list4, 1, addr_of!(uav_all));
                        scr_cursor = 0;
                    }
                    let geom = make_triangle_geom_desc(
                        blas.vertex_count,
                        blas.index_count,
                        blas.vtx_va,
                        blas.idx_va,
                    );
                    let blas_in = BuildRtAsInputs {
                        ty: D3D12_RT_AS_TYPE_BOTTOM_LEVEL,
                        flags: D3D12_RT_AS_BUILD_FLAG_PREFER_FAST_TRACE
                            | D3D12_RT_AS_BUILD_FLAG_ALLOW_UPDATE
                            | D3D12_RT_AS_BUILD_FLAG_PERFORM_UPDATE,
                        num_descs: 1,
                        descs_layout: D3D12_ELEMENTS_LAYOUT_ARRAY,
                        descs_ptr_or_gpu_va: addr_of!(geom) as u64,
                    };
                    let blas_update = BuildRtAsDesc {
                        dest_as_data: blas.blas_va,
                        inputs: blas_in,
                        source_as_data: blas.blas_va,
                        scratch_as_data: tlas_scr_va + scr_cursor,
                    };
                    build_as(list4, addr_of!(blas_update), 0, null());
                    scr_cursor += aligned;
                    any_updated = true;
                }
            }
            if any_updated {
                // Single global UAV barrier covers all batched BLAS updates and shared scratch
                // before the subsequent TLAS build.
                let uav_all = make_uav_barrier(null_mut());
                barrier_fn(list4, 1, addr_of!(uav_all));
            }
        }
    }

    /// # Safety
    /// `list4` must be a valid open `ID3D12GraphicsCommandList4`.
    unsafe fn transition_dx12_frame_targets_for_rt(
        &mut self,
        list4: *mut ComObj,
        args: &Dx12FrameDispatchArgs,
    ) {
        let scaled_uav_res = self.scaled_uav_res as *mut ComObj;
        let out_uav_res = self.out_uav_res as *mut ComObj;
        let hist_in_res = self.history_bufs[args.hist_in_idx].0 as *mut ComObj;
        let hist_out_res = self.history_bufs[args.hist_out_idx].0 as *mut ComObj;
        // SAFETY: Caller guarantees `list4` is open and tracked target states match GPU timeline.
        unsafe {
            let barrier_fn: BarrierFn = vtbl_fn(list4, 26);
            let out_to_uav = make_transition_barrier(
                out_uav_res,
                if self.out_in_copy_source {
                    D3D12_RESOURCE_STATE_COPY_SOURCE
                } else {
                    D3D12_RESOURCE_STATE_COMMON
                },
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            );
            barrier_fn(list4, 1, addr_of!(out_to_uav));
            if args.use_fsr && self.scaled_uav_state != D3D12_RESOURCE_STATE_UNORDERED_ACCESS {
                let s_to_uav = make_transition_barrier(
                    scaled_uav_res,
                    self.scaled_uav_state,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                );
                barrier_fn(list4, 1, addr_of!(s_to_uav));
                self.scaled_uav_state = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
            }
            if self.history_states[args.hist_in_idx]
                != D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE
            {
                let b_in = make_transition_barrier(
                    hist_in_res,
                    self.history_states[args.hist_in_idx],
                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                );
                barrier_fn(list4, 1, addr_of!(b_in));
            }
            if self.history_states[args.hist_out_idx] != D3D12_RESOURCE_STATE_UNORDERED_ACCESS {
                let b_out = make_transition_barrier(
                    hist_out_res,
                    self.history_states[args.hist_out_idx],
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                );
                barrier_fn(list4, 1, addr_of!(b_out));
            }
            self.history_states[args.hist_in_idx] = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
            self.history_states[args.hist_out_idx] = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        }
    }

    /// # Safety
    /// `list4` must be a valid open `ID3D12GraphicsCommandList4` reset for `args.slot_idx`.
    pub(super) unsafe fn record_dx12_rt_and_post_passes(
        &mut self,
        list4: *mut ComObj,
        args: &Dx12FrameDispatchArgs,
        uploads: &mut Dx12PendingFrameUploads,
        uniforms: &GpuFrameUniforms,
    ) {
        let mesh_streams = std::mem::take(&mut uploads.mesh_streams);
        let hist_in_va = self.history_bufs[args.hist_in_idx].1;
        let hist_out_va = self.history_bufs[args.hist_out_idx].1;
        // SAFETY: Caller guarantees `list4` is open and all resources in `args`/`uploads` are valid.
        unsafe {
            self.record_dx12_mesh_streams(list4, args.slot_idx, mesh_streams);
            self.record_dx12_atlas_uploads(
                list4,
                uploads.dyn_stage_res,
                &uploads.atlas_stage_offsets,
            );
            self.record_dx12_deform_vertex_copies(
                list4,
                uploads.dyn_stage_res,
                &uploads.deform_stage_offsets,
            );
            self.transition_dx12_frame_targets_for_rt(list4, args);
            self.record_dx12_deform_blas_rebuilds(list4, args.slot_idx, &uploads.deform_batch);

            let barrier_fn: BarrierFn = vtbl_fn(list4, 26);
            let build_as: BuildRtAsFn = vtbl_fn(list4, 72);
            let set_pso: SetPsoFn = vtbl_fn(list4, 25);
            let set_rs: SetRootSigFn = vtbl_fn(list4, 29);
            let set_cbv: SetRootGpuVaFn = vtbl_fn(list4, 37);
            let set_srv: SetRootGpuVaFn = vtbl_fn(list4, 39);
            let set_uav: SetRootGpuVaFn = vtbl_fn(list4, 41);
            let dispatch: DispatchFn = vtbl_fn(list4, 14);
            let end_query: EndQueryFn = vtbl_fn(list4, 53);

            let tlas_res = self.ring_slots[args.slot_idx].tlas_res as *mut ComObj;
            let tlas_va = self.ring_slots[args.slot_idx].tlas_va;
            let tlas_scr_va = self.ring_slots[args.slot_idx].tlas_scr_va;
            let slot_qh = self.ring_slots[args.slot_idx].query_heap as *mut ComObj;
            let tlas_in = BuildRtAsInputs {
                ty: D3D12_RT_AS_TYPE_TOP_LEVEL,
                flags: D3D12_RT_AS_BUILD_FLAG_PREFER_FAST_TRACE,
                num_descs: self.rt_insts_scratch.len() as u32,
                descs_layout: D3D12_ELEMENTS_LAYOUT_ARRAY,
                descs_ptr_or_gpu_va: args.inst_va,
            };
            let tlas_build = BuildRtAsDesc {
                dest_as_data: tlas_va,
                inputs: tlas_in,
                source_as_data: 0,
                scratch_as_data: tlas_scr_va,
            };
            build_as(list4, addr_of!(tlas_build), 0, null());
            let tlas_uav = make_uav_barrier(tlas_res);
            barrier_fn(list4, 1, addr_of!(tlas_uav));

            set_pso(list4, self.pso as *mut ComObj);
            set_rs(list4, self.root_sig as *mut ComObj);
            set_cbv(list4, 0, args.cbv_va);
            set_srv(list4, 1, tlas_va);
            set_srv(list4, 2, self.verts_srv_va);
            set_srv(list4, 3, self.tris_srv_va);
            set_srv(list4, 4, args.meta_va);
            set_srv(list4, 5, args.mat_va);
            set_srv(list4, 6, args.lgt_va);
            set_uav(
                list4,
                7,
                if args.use_fsr {
                    self.scaled_uav_va
                } else {
                    self.out_uav_va
                },
            );
            set_srv(list4, 8, self.pbr_atlas_srv_va);
            set_srv(list4, 9, self.ui_atlas_srv_va);
            set_srv(list4, 10, hist_in_va);
            set_uav(list4, 11, hist_out_va);
            dispatch(
                list4,
                args.render_w.div_ceil(8),
                args.render_h.div_ceil(8),
                1,
            );
            if !slot_qh.is_null() {
                end_query(list4, slot_qh, D3D12_QUERY_TYPE_TIMESTAMP, 1);
            }
            self.record_dx12_fsr_and_vfx_passes(list4, args, uniforms);
        }
    }

    /// # Safety
    /// `list4` must be a valid open `ID3D12GraphicsCommandList4` immediately after primary RT dispatch.
    unsafe fn record_dx12_fsr_and_vfx_passes(
        &mut self,
        list4: *mut ComObj,
        args: &Dx12FrameDispatchArgs,
        uniforms: &GpuFrameUniforms,
    ) {
        let scaled_uav_res = self.scaled_uav_res as *mut ComObj;
        let out_uav_res = self.out_uav_res as *mut ComObj;
        let slot_qh = self.ring_slots[args.slot_idx].query_heap as *mut ComObj;
        // SAFETY: Caller guarantees `list4` is open and RT pass wrote `scaled_uav_res`/`out_uav_res`.
        unsafe {
            let barrier_fn: BarrierFn = vtbl_fn(list4, 26);
            let set_pso: SetPsoFn = vtbl_fn(list4, 25);
            let set_rs: SetRootSigFn = vtbl_fn(list4, 29);
            let set_srv: SetRootGpuVaFn = vtbl_fn(list4, 39);
            let set_uav: SetRootGpuVaFn = vtbl_fn(list4, 41);
            let dispatch: DispatchFn = vtbl_fn(list4, 14);
            let end_query: EndQueryFn = vtbl_fn(list4, 53);

            if args.use_fsr {
                let s_to_srv = make_transition_barrier(
                    scaled_uav_res,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                );
                barrier_fn(list4, 1, addr_of!(s_to_srv));
                self.scaled_uav_state = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
                set_pso(list4, self.fsr_pso as *mut ComObj);
                set_srv(list4, 2, args.fsr_uni_va);
                set_srv(list4, 3, self.scaled_uav_va);
                set_uav(list4, 7, self.out_uav_va);
                dispatch(list4, self.width.div_ceil(8), self.height.div_ceil(8), 1);
            }
            if !slot_qh.is_null() {
                end_query(list4, slot_qh, D3D12_QUERY_TYPE_TIMESTAMP, 2);
            }
            if let Some(ref mut vfx) = self.gpu_vfx_pool {
                vfx.record_on_command_list(
                    list4,
                    args.slot_idx,
                    uniforms,
                    out_uav_res,
                    self.out_uav_va,
                );
                if args.run_gpu_ui {
                    set_rs(list4, self.root_sig as *mut ComObj);
                }
            }
        }
    }

    /// # Safety
    /// `list4` must be an open `ID3D12GraphicsCommandList4` and `guard.swapchain` must be valid.
    /// Caller owns and must release any non-null returned backbuffer `ID3D12Resource`.
    unsafe fn record_dx12_direct_swapchain_copy(
        &mut self,
        list4: *mut ComObj,
        guard: &Dx12HardwareRuntime,
    ) -> *mut ComObj {
        let out_uav_res = self.out_uav_res as *mut ComObj;
        let sc = guard.swapchain as *mut ComObj;
        let mut backbuffer: *mut ComObj = null_mut();
        let tight_row_bytes = self.width * 4;
        let row_pitch = align_d3d12_row_pitch(self.width);
        // SAFETY: Acquires current `IDXGISwapChain3` backbuffer and copies `out_uav_res` in VRAM,
        // padding rows to `D3D12_TEXTURE_DATA_PITCH_ALIGNMENT` (256 bytes) when needed.
        unsafe {
            let barrier_fn: BarrierFn = vtbl_fn(list4, 26);
            let copy_buf: CopyBufFn = vtbl_fn(list4, 15);
            let copy_tex: CopyTexFn = vtbl_fn(list4, 16);
            let qi_sc: ComQiFn = vtbl_fn(sc, 0);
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
                let src_res = if row_pitch == tight_row_bytes {
                    out_uav_res
                } else {
                    let pitched = self.out_pitched_res as *mut ComObj;
                    if self.out_pitched_state != D3D12_RESOURCE_STATE_COPY_DEST {
                        let p_to_dst = make_transition_barrier(
                            pitched,
                            self.out_pitched_state,
                            D3D12_RESOURCE_STATE_COPY_DEST,
                        );
                        barrier_fn(list4, 1, addr_of!(p_to_dst));
                    }
                    let tight_u64 = u64::from(tight_row_bytes);
                    let pitch_u64 = u64::from(row_pitch);
                    for y in 0..u64::from(self.height) {
                        copy_buf(
                            list4,
                            pitched,
                            y * pitch_u64,
                            out_uav_res,
                            y * tight_u64,
                            tight_u64,
                        );
                    }
                    let p_to_src = make_transition_barrier(
                        pitched,
                        D3D12_RESOURCE_STATE_COPY_DEST,
                        D3D12_RESOURCE_STATE_COPY_SOURCE,
                    );
                    barrier_fn(list4, 1, addr_of!(p_to_src));
                    self.out_pitched_state = D3D12_RESOURCE_STATE_COPY_SOURCE;
                    pitched
                };
                let bb_to_dst = make_transition_barrier(
                    backbuffer,
                    D3D12_RESOURCE_STATE_PRESENT,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                );
                barrier_fn(list4, 1, addr_of!(bb_to_dst));
                let dst_loc = D3d12TextureCopyLocation {
                    p_resource: backbuffer,
                    ty: 0,
                    u: D3d12CopyLocationUnion {
                        subresource_index: 0,
                    },
                };
                let src_loc = D3d12TextureCopyLocation {
                    p_resource: src_res,
                    ty: 1,
                    u: D3d12CopyLocationUnion {
                        placed_footprint: D3d12PlacedSubresourceFootprint {
                            offset: 0,
                            format: DXGI_FORMAT_R8G8B8A8_UNORM,
                            width: self.width,
                            height: self.height,
                            depth: 1,
                            row_pitch,
                        },
                    },
                };
                copy_tex(list4, addr_of!(dst_loc), 0, 0, 0, addr_of!(src_loc), null());
                let bb_to_pres = make_transition_barrier(
                    backbuffer,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    D3D12_RESOURCE_STATE_PRESENT,
                );
                barrier_fn(list4, 1, addr_of!(bb_to_pres));
            }
        }
        backbuffer
    }

    /// # Safety
    /// `list4` must be a valid open `ID3D12GraphicsCommandList4` ready for UI composite, readback,
    /// direct swapchain copy, close, queue submission, and swapchain present.
    pub(super) unsafe fn record_dx12_ui_and_present(
        &mut self,
        list4: *mut ComObj,
        guard: &Dx12HardwareRuntime,
        args: &Dx12FrameDispatchArgs,
        can_direct_gpu_present: bool,
        need_readback_copy: bool,
    ) -> Hresult {
        let out_uav_res = self.out_uav_res as *mut ComObj;
        let out_rb_res = self.out_rb_res as *mut ComObj;
        let out_bytes = u64::from(self.width) * u64::from(self.height) * 4;
        let slot_qh = self.ring_slots[args.slot_idx].query_heap as *mut ComObj;
        let slot_qrb = self.ring_slots[args.slot_idx].query_rb_res as *mut ComObj;
        let queue = guard.command_queue as *mut ComObj;
        let mut present_hr: Hresult = 0;

        // SAFETY: Records optional GPU UI/MSDF pass, timestamp resolution, optional readback/direct
        // VRAM swapchain `CopyTextureRegion`, closes & submits `list4`, and presents swapchain.
        unsafe {
            let barrier_fn: BarrierFn = vtbl_fn(list4, 26);
            let set_pso: SetPsoFn = vtbl_fn(list4, 25);
            let set_cbv: SetRootGpuVaFn = vtbl_fn(list4, 37);
            let set_srv: SetRootGpuVaFn = vtbl_fn(list4, 39);
            let set_uav: SetRootGpuVaFn = vtbl_fn(list4, 41);
            let dispatch: DispatchFn = vtbl_fn(list4, 14);
            let copy_buf: CopyBufFn = vtbl_fn(list4, 15);
            let end_query: EndQueryFn = vtbl_fn(list4, 53);
            let resolve_query: ResolveQueryFn = vtbl_fn(list4, 54);

            if args.run_gpu_ui {
                let uav_b = make_uav_barrier(out_uav_res);
                barrier_fn(list4, 1, addr_of!(uav_b));
                set_pso(list4, self.ui_pso as *mut ComObj);
                set_cbv(list4, 0, args.ui_cbv_va);
                set_srv(list4, 2, args.ui_q_va);
                set_srv(list4, 3, args.ui_g_va);
                set_srv(list4, 4, self.msdf_srv_va);
                set_srv(list4, 5, args.ui_ov_va);
                set_uav(list4, 7, self.out_uav_va);
                set_srv(list4, 8, self.pbr_atlas_srv_va);
                set_srv(list4, 9, self.ui_atlas_srv_va);
                dispatch(list4, self.width.div_ceil(16), self.height.div_ceil(16), 1);
            }
            if !slot_qh.is_null() {
                end_query(list4, slot_qh, D3D12_QUERY_TYPE_TIMESTAMP, 3);
            }

            let to_copy = make_transition_barrier(
                out_uav_res,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            );
            barrier_fn(list4, 1, addr_of!(to_copy));
            self.out_in_copy_source = true;

            if need_readback_copy {
                copy_buf(list4, out_rb_res, 0, out_uav_res, 0, out_bytes);
            }

            let backbuffer = if can_direct_gpu_present {
                self.record_dx12_direct_swapchain_copy(list4, guard)
            } else {
                null_mut()
            };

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
                let present_flags = if !guard.swapchain_vsync && guard.tearing_supported {
                    DXGI_PRESENT_ALLOW_TEARING
                } else {
                    0
                };
                present_hr = present_fn(sc, u32::from(guard.swapchain_vsync), present_flags);
                com_release(backbuffer);
                self.zero_copy_presents += 1;
            }
        }
        present_hr
    }

    pub(super) fn finish_dx12_frame_sync_and_readback(
        &mut self,
        guard: &mut Dx12HardwareRuntime,
        slot_idx: usize,
        need_readback_copy: bool,
        fallback_cpu_present: bool,
        readback_rgba: bool,
    ) -> Result<Option<Vec<u8>>, RhiError> {
        let completed = guard.completed_fence_value();
        if completed == u64::MAX {
            return Err(RhiError::DeviceLost);
        }
        self.fence_seq = self.fence_seq.max(completed).saturating_add(1);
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
            let out_bytes = u64::from(self.width) * u64::from(self.height) * 4;
            let out_rb_res = self.out_rb_res as *mut ComObj;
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
        Ok(rgba_out)
    }
}
