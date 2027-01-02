use std::mem::size_of;
use std::ptr::{addr_of, addr_of_mut, copy_nonoverlapping, null, null_mut};

use monorok_rhi::{
    GpuBindSkinVertex, GpuDecalCmd, GpuFogVolume, GpuFrameTimings, GpuMaterial, GpuVfxEmitterCmd,
    RhiError,
};

use crate::vk_common::compile_cached_pso;
use crate::vk_gpu_vfx::{VfxPipelineAttachments, VulkanGpuVfxPool};
use crate::vk_hal::imp::{
    VkBufferCopy, VkCommandBufferBeginInfo, VkDescriptorBufferInfo, VkDescriptorSet,
    VkDescriptorSetAllocateInfo, VkDescriptorSetLayoutBinding, VkSubmitInfo, VkWriteDescriptorSet,
    STYPE_COMMAND_BUFFER_BEGIN_INFO, STYPE_DESCRIPTOR_SET_ALLOCATE_INFO, STYPE_SUBMIT_INFO,
    STYPE_WRITE_DESCRIPTOR_SET, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
    VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, VK_DESCRIPTOR_TYPE_SAMPLER,
    VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT, VK_SUCCESS,
};

use crate::vk_rt::VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
use crate::vk_vsm_decal_fog_bcn::VulkanModernDecalFogVsm;
use crate::GpuRtMeshAsset;

/// Creation parameters for [`VulkanModernRasterPipeline`].
#[allow(clippy::wildcard_imports)]
use super::*;

impl VulkanModernRasterPipeline {
    #[must_use]
    pub const fn last_gpu_timings(&self) -> GpuFrameTimings {
        self.last_gpu_timings
    }

    #[must_use]
    pub fn mesh_count(&self) -> usize {
        self.mesh_slices.len()
    }

    #[must_use]
    pub const fn meshlet_count(&self) -> usize {
        self.total_packed_meshlets as usize
    }

    /// Compiles and attaches `csFsrEasuRcasUpscale` (`shaders/temporal_upscale_fsr.slang`) for
    /// zero-reallocation dynamic sub-native 3D upsampling (`REN-M05`).
    ///
    /// # Errors
    /// Returns [`RhiError`] if SPIR-V compilation fails.
    pub fn enable_fsr_upscaler(&mut self, fsr_spirv: &[u8]) -> Result<(), RhiError> {
        let bindings = [sbo_binding(0), sbo_binding(1), sbo_binding(2)];
        let guard = self.hw.lock().map_err(|_| RhiError::BackendInitFailed)?;
        let pso = compile_cached_pso(&guard, fsr_spirv, "csFsrEasuRcasUpscale", &bindings)?;
        drop(guard);
        self.fsr_pso = Some(pso);
        Ok(())
    }

    /// Compiles and attaches the 5-kernel GPU `vkCmdDispatchIndirect` compaction + Two-Phase
    /// disocclusion-free `Hi-Z` culling pipeline (`REN-M01`, `D-033`):
    /// 1. `csClassifyMeshletsPhase1`
    /// 2. `csBinCompactedPhase1` (`vkCmdDispatchIndirect` @ offset `0`)
    /// 3. `csClearPhase2TileBins`
    /// 4. `csRetestAndBinPhase2` (`vkCmdDispatchIndirect` @ offset `16`)
    /// 5. `csRasterVis64MergePhase2`
    ///
    /// # Errors
    /// Returns [`RhiError`] if SPIR-V compilation fails.
    pub fn enable_two_phase_indirect_culling(
        &mut self,
        classify_spv: &[u8],
        bin_p1_spv: &[u8],
        clear_p2_spv: &[u8],
        retest_p2_spv: &[u8],
        merge_p2_spv: &[u8],
    ) -> Result<(), RhiError> {
        if self.two_phase_psos.is_some() {
            return Ok(());
        }
        let modern_bindings = [
            sbo_binding(0),
            sbo_binding(1),
            sbo_binding(2),
            sbo_binding(3),
            sbo_binding(4),
            sbo_binding(5),
            sbo_binding(6),
            VkDescriptorSetLayoutBinding {
                binding: 7,
                descriptor_type: VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                descriptor_count: 1,
                stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
                p_immutable_samplers: null(),
            },
            VkDescriptorSetLayoutBinding {
                binding: 8,
                descriptor_type: VK_DESCRIPTOR_TYPE_SAMPLER,
                descriptor_count: 1,
                stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
                p_immutable_samplers: null(),
            },
            sbo_binding(9),
            sbo_binding(10),
            sbo_binding(11),
            sbo_binding(12),
            sbo_binding(13),
            sbo_binding(14),
            sbo_binding(15),
            sbo_binding(16),
            sbo_binding(17),
        ];
        let guard = self.hw.lock().map_err(|_| RhiError::BackendInitFailed)?;
        let p0 = compile_cached_pso(
            &guard,
            classify_spv,
            "csClassifyMeshletsPhase1",
            &modern_bindings,
        )?;
        let p1 = compile_cached_pso(&guard, bin_p1_spv, "csBinCompactedPhase1", &modern_bindings)?;
        let p2 = compile_cached_pso(
            &guard,
            clear_p2_spv,
            "csClearPhase2TileBins",
            &modern_bindings,
        )?;
        let p3 = compile_cached_pso(
            &guard,
            retest_p2_spv,
            "csRetestAndBinPhase2",
            &modern_bindings,
        )?;
        let p4 = compile_cached_pso(
            &guard,
            merge_p2_spv,
            "csRasterVis64MergePhase2",
            &modern_bindings,
        )?;
        drop(guard);
        self.two_phase_psos = Some([p0, p1, p2, p3, p4]);
        Ok(())
    }

    #[must_use]
    pub const fn has_two_phase_indirect_culling(&self) -> bool {
        self.two_phase_psos.is_some()
    }

    #[must_use]
    pub const fn indirect_dispatches_executed(&self) -> u64 {
        self.indirect_dispatches_executed
    }

    /// Reads back the number of Phase 2 temporal-occluded meshlets rescued in the same frame after
    /// re-testing against current-frame `Hi-Z` (`REN-M01`, `D-033`).
    ///
    /// # Errors
    /// Returns [`RhiError`] if staging allocation or synchronization fails.
    pub fn readback_disoccluded_meshlets(&self) -> Result<u32, RhiError> {
        self.readback_tile_bin_header_word(4)
    }

    /// Sets the dynamic 3D render resolution scale (`0.50..=1.0`) and `RCAS` sharpness (`0.0..=1.0`)
    /// with **zero** `vkDeviceWaitIdle` or VRAM reallocations (`REN-M05`).
    pub fn set_render_scale(&mut self, scale: f32, sharpness: f32) {
        self.render_scale = scale.clamp(0.50, 1.0);
        self.fsr_sharpness = sharpness.clamp(0.0, 1.0);
    }

    #[must_use]
    pub const fn render_scale(&self) -> f32 {
        self.render_scale
    }

    #[must_use]
    pub const fn pbr_tile_capacity(&self) -> u32 {
        let g = self.atlas_w / self.atlas_tile_px;
        if g > 1 {
            g * g
        } else {
            1
        }
    }

    #[must_use]
    pub const fn ui_tile_capacity(&self) -> u32 {
        let g = self.ui_atlas_w / self.ui_atlas_tile_px;
        if g > 1 {
            g * g
        } else {
            1
        }
    }

    #[must_use]
    pub const fn material_capacity(&self) -> usize {
        (self.mats_size as usize) / size_of::<GpuMaterial>()
    }

    /// Stages updated materials in CPU memory for race-free per-slot upload on each idle
    /// `ModernRingSlot` without rebuilding meshes, atlases, or PSOs.
    pub fn update_materials(&mut self, materials: &[GpuMaterial]) {
        if materials.is_empty() {
            return;
        }
        let max_mats = self.material_capacity();
        let capped = &materials[..materials.len().min(max_mats)];
        self.cached_materials.clear();
        self.cached_materials.extend_from_slice(capped);
        self.materials_generation = self.materials_generation.wrapping_add(1).max(1);
    }

    /// Queues a batch of initial `tile_px × tile_px` `RGBA8` PBR/sprite tiles for upload.
    ///
    /// # Errors
    /// Returns [`RhiError::InvalidDescriptorSlot`] if any tile slice is invalid.
    pub fn upload_pbr_tiles_batch(&mut self, tiles: &[Vec<u8>]) -> Result<(), RhiError> {
        let tp = self.atlas_tile_px;
        let cap = self.pbr_tile_capacity() as usize;
        for (idx, tile) in tiles.iter().enumerate().take(cap) {
            self.queue_pbr_atlas_tile_update(idx as u32, tp, tp, tile)?;
        }
        Ok(())
    }

    /// Queues a dynamic `RGBA8` PBR/sprite tile update for GPU mip-chain upload on the next frame.
    ///
    /// # Errors
    /// Returns [`RhiError::InvalidDescriptorSlot`] if dimensions or buffer length are invalid.
    pub fn queue_pbr_atlas_tile_update(
        &mut self,
        tile_index: u32,
        src_w: u32,
        src_h: u32,
        rgba8: &[u8],
    ) -> Result<(), RhiError> {
        if src_w == 0
            || src_h == 0
            || rgba8.len() < (src_w as usize) * (src_h as usize) * 4
            || tile_index >= self.pbr_tile_capacity()
        {
            return Err(RhiError::InvalidDescriptorSlot);
        }
        if let Some(existing) = self
            .queued_tile_updates
            .iter_mut()
            .find(|u| u.tile_index == tile_index)
        {
            existing.src_w = src_w;
            existing.src_h = src_h;
            existing.rgba8.clear();
            existing.rgba8.extend_from_slice(rgba8);
        } else {
            self.queued_tile_updates.push(QueuedTileUpdate {
                tile_index,
                src_w,
                src_h,
                rgba8: rgba8.to_vec(),
            });
        }
        Ok(())
    }

    /// Queues a crisp `1024×1024` (or `ui_atlas_tile_px`) UI sprite/bitmap-font sheet tile upload.
    ///
    /// # Errors
    /// Returns [`RhiError::InvalidDescriptorSlot`] if dimensions, buffer length, or `tile_index` are invalid.
    pub fn queue_ui_atlas_tile_update(
        &mut self,
        tile_index: u32,
        src_w: u32,
        src_h: u32,
        rgba8: &[u8],
    ) -> Result<(), RhiError> {
        if src_w == 0
            || src_h == 0
            || rgba8.len() < (src_w as usize) * (src_h as usize) * 4
            || tile_index >= self.ui_tile_capacity()
        {
            return Err(RhiError::InvalidDescriptorSlot);
        }
        if let Some(existing) = self
            .queued_ui_tile_updates
            .iter_mut()
            .find(|u| u.tile_index == tile_index)
        {
            existing.src_w = src_w;
            existing.src_h = src_h;
            existing.rgba8.clear();
            existing.rgba8.extend_from_slice(rgba8);
        } else {
            self.queued_ui_tile_updates.push(QueuedTileUpdate {
                tile_index,
                src_w,
                src_h,
                rgba8: rgba8.to_vec(),
            });
        }
        Ok(())
    }

    /// Appends newly streamed runtime meshes into `verts_buf` in place without rebuilding existing
    /// meshes, atlases, or compute PSOs.
    ///
    /// # Errors
    /// Returns [`RhiError`] if pre-allocated slack capacity in `verts_buf` is exceeded.
    #[allow(clippy::too_many_lines)]
    pub fn append_meshes(
        &mut self,
        meshes: &[GpuRtMeshAsset],
        deformable_flags: &[bool],
    ) -> Result<(), RhiError> {
        if meshes.is_empty() {
            return Ok(());
        }
        let base_vtx = self.total_packed_verts;
        let base_idx = self.total_packed_indices;
        let base_ml = self.total_packed_meshlets;
        let mut new_verts: Vec<GpuModernVertex> = Vec::new();
        let mut new_indices: Vec<u32> = Vec::new();
        let mut new_meshlets: Vec<GpuModernMeshlet> = Vec::new();
        let mut new_slices: Vec<ModernMeshSlice> = Vec::with_capacity(meshes.len());
        let mut max_new_deform = 0usize;

        for (mi, mesh) in meshes.iter().enumerate() {
            if mesh.positions.len() < 3 || mesh.indices.len() < 3 || mesh.indices.len() % 3 != 0 {
                return Err(RhiError::InvalidDescriptorSlot);
            }
            let is_def = deformable_flags.get(mi).copied().unwrap_or(false);
            if is_def {
                max_new_deform = max_new_deform.max(mesh.positions.len());
            }
            let first_vertex = base_vtx + (new_verts.len() as u32);
            let v_cnt = mesh.positions.len();
            for vi in 0..v_cnt {
                let uv = mesh.uvs.get(vi).copied().unwrap_or([0.0, 0.0]);
                let nrm = mesh.normals.get(vi).copied().unwrap_or([0.0, 1.0, 0.0]);
                new_verts.push(GpuModernVertex {
                    position: mesh.positions[vi],
                    u: uv[0],
                    normal: nrm,
                    v: uv[1],
                });
            }
            let (rel_first_ml, ml_cnt) = build_meshlets_into(
                &mesh.positions,
                &mesh.indices,
                first_vertex,
                is_def,
                &mut new_indices,
                &mut new_meshlets,
            );
            new_slices.push(ModernMeshSlice {
                first_vertex,
                vertex_count: v_cnt as u32,
                first_meshlet: base_ml + rel_first_ml,
                meshlet_count: ml_cnt,
                deformable: is_def,
                uvs: mesh.uvs.clone(),
            });
        }
        for ml in &mut new_meshlets {
            ml.first_index += base_idx;
        }

        let vtx_dst_off = u64::from(base_vtx) * (size_of::<GpuModernVertex>() as u64);
        let idx_dst_off = u64::from(base_idx) * 4;
        let ml_dst_off = u64::from(base_ml) * (size_of::<GpuModernMeshlet>() as u64);
        let vtx_bytes = as_pod_bytes(&new_verts);
        let idx_bytes = as_pod_bytes(&new_indices);
        let ml_bytes = as_pod_bytes(&new_meshlets);
        let vtx_byte_len = vtx_bytes.len() as u64;
        let idx_byte_len = idx_bytes.len() as u64;
        let ml_byte_len = ml_bytes.len() as u64;
        if vtx_dst_off + vtx_byte_len > self.verts_size
            || idx_dst_off + idx_byte_len > self.indices_size
            || ml_dst_off + ml_byte_len > self.meshlets_size
        {
            return Err(RhiError::OutOfDeviceMemory);
        }
        if max_new_deform > 0 {
            let req_bytes = max_new_deform * size_of::<GpuModernVertex>();
            for slot in &self.ring_slots {
                if slot
                    .deform_vtx_upload
                    .as_ref()
                    .is_none_or(|u| u.cap_bytes < req_bytes)
                {
                    return Err(RhiError::OutOfDeviceMemory);
                }
            }
        }

        let mut combined_stage =
            Vec::with_capacity(vtx_bytes.len() + idx_bytes.len() + ml_bytes.len());
        combined_stage.extend_from_slice(vtx_bytes);
        let idx_src_off = combined_stage.len() as u64;
        combined_stage.extend_from_slice(idx_bytes);
        let ml_src_off = combined_stage.len() as u64;
        combined_stage.extend_from_slice(ml_bytes);

        let guard = self.hw.lock().map_err(|_| RhiError::BackendInitFailed)?;
        let (stage_buf, stage_mem) = guard.create_host_buffer(
            (combined_stage.len() as u64).max(16),
            VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            Some(&combined_stage),
        )?;
        drop(guard);

        self.queued_mesh_streams.push(QueuedModernMeshStream {
            stage_buf,
            stage_mem,
            c_vtx: VkBufferCopy {
                src_offset: 0,
                dst_offset: vtx_dst_off,
                size: vtx_byte_len,
            },
            c_idx: VkBufferCopy {
                src_offset: idx_src_off,
                dst_offset: idx_dst_off,
                size: idx_byte_len,
            },
            c_ml: VkBufferCopy {
                src_offset: ml_src_off,
                dst_offset: ml_dst_off,
                size: ml_byte_len,
            },
        });

        self.total_packed_verts = base_vtx + (new_verts.len() as u32);
        self.total_packed_indices = base_idx + (new_indices.len() as u32);
        self.total_packed_meshlets = base_ml + (new_meshlets.len() as u32);
        self.mesh_slices.extend(new_slices);
        Ok(())
    }

    /// Queues deformed / GPU-skinned mesh positions + normals for upload into `verts_buf`.
    ///
    /// # Errors
    /// Returns [`RhiError::InvalidDescriptorSlot`] if `mesh_index` or vertex count mismatches.
    pub fn update_deformable_mesh(
        &mut self,
        mesh_index: usize,
        new_positions: &[[f32; 3]],
        new_normals: &[[f32; 3]],
    ) -> Result<(), RhiError> {
        let Some(slice) = self.mesh_slices.get(mesh_index) else {
            return Err(RhiError::InvalidDescriptorSlot);
        };
        if new_positions.len() != slice.vertex_count as usize {
            return Err(RhiError::InvalidDescriptorSlot);
        }
        let mut packed = Vec::with_capacity(new_positions.len());
        for (vi, &pos) in new_positions.iter().enumerate() {
            let uv = slice.uvs.get(vi).copied().unwrap_or([0.0, 0.0]);
            let nrm = new_normals.get(vi).copied().unwrap_or([0.0, 1.0, 0.0]);
            packed.push(GpuModernVertex {
                position: pos,
                u: uv[0],
                normal: nrm,
                v: uv[1],
            });
        }
        self.pending_deform_updates
            .push((slice.first_vertex, as_pod_bytes(&packed).to_vec()));
        Ok(())
    }

    /// Compiles and attaches `csSkinModernVerticesBatch` (`shaders/gpu_skinning.slang`) for
    /// zero-readback inline GPU skeletal skinning directly into `verts_buf` (`ANIM-003`).
    ///
    /// # Errors
    /// Returns [`RhiError`] if SPIR-V compilation or descriptor allocation fails.
    pub fn enable_gpu_skinning(&mut self, modern_skin_spirv: &[u8]) -> Result<(), RhiError> {
        if self.skin_pso.is_some() {
            return Ok(());
        }
        let skin_bindings = [
            sbo_binding(0),
            sbo_binding(1),
            sbo_binding(2),
            sbo_binding(3),
        ];
        let guard = self.hw.lock().map_err(|_| RhiError::BackendInitFailed)?;
        let pso = compile_cached_pso(
            &guard,
            modern_skin_spirv,
            "csSkinModernVerticesBatch",
            &skin_bindings,
        )?;
        for slot in &mut self.ring_slots {
            let mut set: VkDescriptorSet = 0;
            let ds_ai = VkDescriptorSetAllocateInfo {
                s_type: STYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
                p_next: null(),
                descriptor_pool: slot.desc_pool,
                descriptor_set_count: 1,
                p_set_layouts: addr_of!(pso.dsl),
            };
            // SAFETY: Allocates `skin_set` from `slot.desc_pool` (`max_sets = 4`) and binds the 4 SBOs.
            unsafe {
                if (guard.dev_fns.allocate_descriptor_sets)(
                    guard.device,
                    addr_of!(ds_ai),
                    addr_of_mut!(set),
                ) != VK_SUCCESS
                {
                    return Err(RhiError::BackendInitFailed);
                }
                let bufs = [
                    VkDescriptorBufferInfo {
                        buffer: slot.skin_jobs_upload.buf,
                        offset: 0,
                        range: slot.skin_jobs_upload.cap_bytes as u64,
                    },
                    VkDescriptorBufferInfo {
                        buffer: self.skin_bind_upload.buf,
                        offset: 0,
                        range: self.skin_bind_upload.cap_bytes as u64,
                    },
                    VkDescriptorBufferInfo {
                        buffer: slot.skin_bones_upload.buf,
                        offset: 0,
                        range: slot.skin_bones_upload.cap_bytes as u64,
                    },
                    VkDescriptorBufferInfo {
                        buffer: self.verts_buf,
                        offset: 0,
                        range: self.verts_size,
                    },
                ];
                let mut writes = Vec::with_capacity(4);
                for (bi, b_info) in bufs.iter().enumerate() {
                    writes.push(VkWriteDescriptorSet {
                        s_type: STYPE_WRITE_DESCRIPTOR_SET,
                        p_next: null(),
                        dst_set: set,
                        dst_binding: bi as u32,
                        dst_array_element: 0,
                        descriptor_count: 1,
                        descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                        p_image_info: null(),
                        p_buffer_info: addr_of!(*b_info),
                        p_texel_buffer_view: null(),
                    });
                }
                (guard.dev_fns.update_descriptor_sets)(
                    guard.device,
                    writes.len() as u32,
                    writes.as_ptr(),
                    0,
                    null(),
                );
            }
            slot.skin_set = set;
        }
        drop(guard);
        self.skin_pso = Some(pso);
        Ok(())
    }

    #[must_use]
    pub const fn has_gpu_skinning(&self) -> bool {
        self.skin_pso.is_some()
    }

    #[must_use]
    pub const fn gpu_skin_dispatches_executed(&self) -> u64 {
        self.gpu_skin_dispatches_executed
    }

    fn vfx_attachments(&self) -> VfxPipelineAttachments {
        VfxPipelineAttachments {
            is_primary_renderer: false,
            out_width: self.width,
            out_height: self.height,
            modern_depth_buf: self.depth_buf,
            modern_depth_size: self.depth_size,
            modern_hiz_buf: self.hiz_buf,
            modern_hiz_size: self.hiz_size,
            primary_gbuffer_buf: 0,
            primary_gbuffer_size: 0,
            primary_sharc_buf: 0,
            primary_sharc_size: 0,
            final_rgba_buf: self.final_rgba_buf,
            final_rgba_size: self.final_rgba_size,
        }
    }

    /// Attaches the 4-cascade `VSM` shadow, `DBuffer` OBB decal, and temporal `80×45×48` 3D froxel
    /// volumetric fog compute stack (`REN-M06`, `REN-M09`, `REN-H07`).
    ///
    /// # Errors
    /// Returns [`RhiError`] if PSO compilation or VRAM buffer allocation fails.
    pub fn enable_vsm_decal_fog_stack(
        &mut self,
        decal_spirv: Option<&[u8]>,
        froxel_spirvs: Option<&[Vec<u8>; 3]>,
        vsm_spirvs: Option<&[Vec<u8>; 5]>,
    ) -> Result<(), RhiError> {
        if self.decal_fog_vsm.is_some() {
            return Ok(());
        }
        let guard = self.hw.lock().map_err(|_| RhiError::BackendInitFailed)?;
        let stack = VulkanModernDecalFogVsm::create(
            &guard,
            self.width,
            self.height,
            decal_spirv,
            froxel_spirvs,
            vsm_spirvs,
            self.depth_buf,
            self.depth_size,
            self.ring_slots[0].lights_upload.buf,
            self.ring_slots[1].lights_upload.buf,
            self.ring_slots[0].lights_upload.cap_bytes as u64,
            self.pbr_atlas_view,
            self.pbr_atlas_sampler,
            self.final_rgba_buf,
            self.final_rgba_size,
        )?;
        drop(guard);
        self.decal_fog_vsm = Some(stack);
        Ok(())
    }

    pub fn set_projected_decals(&mut self, decals: &[GpuDecalCmd]) {
        if let Some(ref mut st) = self.decal_fog_vsm {
            st.queued_decals.clear();
            st.queued_decals
                .extend_from_slice(&decals[..decals.len().min(monorok_rhi::MAX_GPU_DECALS)]);
        }
    }

    pub fn set_fog_volumes(&mut self, volumes: &[GpuFogVolume]) {
        if let Some(ref mut st) = self.decal_fog_vsm {
            st.queued_fog_volumes.clear();
            st.queued_fog_volumes
                .extend_from_slice(&volumes[..volumes.len().min(monorok_rhi::MAX_GPU_FOG_VOLUMES)]);
        }
    }

    pub fn set_vsm_enabled(&mut self, enabled: bool) {
        if let Some(ref mut st) = self.decal_fog_vsm {
            st.vsm_enabled = enabled;
        }
    }

    /// Attaches the persistent `65,536`-particle `DEVICE_LOCAL` GPU compute VFX pool (`SHD-004`).
    ///
    /// # Errors
    /// Returns [`RhiError`] if SPIR-V PSO compilation or VRAM buffer allocation fails.
    pub fn enable_gpu_vfx_pool(
        &mut self,
        clear_spirv: &[u8],
        step_spirv: &[u8],
        composite_spirv: &[u8],
    ) -> Result<(), RhiError> {
        if self.gpu_vfx_pool.is_some() {
            return Ok(());
        }
        let att = self.vfx_attachments();
        let guard = self.hw.lock().map_err(|_| RhiError::BackendInitFailed)?;
        let pool =
            VulkanGpuVfxPool::create(&guard, clear_spirv, step_spirv, composite_spirv, &att)?;
        drop(guard);
        self.gpu_vfx_pool = Some(pool);
        Ok(())
    }

    #[must_use]
    pub const fn has_gpu_vfx_pool(&self) -> bool {
        self.gpu_vfx_pool.is_some()
    }

    pub fn queue_gpu_vfx_emitters(
        &mut self,
        emitters: &[GpuVfxEmitterCmd],
        dt_sec: f32,
        active_pool_limit: u32,
        reset_pool: bool,
    ) {
        if let Some(ref mut pool) = self.gpu_vfx_pool {
            pool.queue_emitters(emitters, dt_sec, active_pool_limit, reset_pool);
        }
    }

    #[must_use]
    pub fn gpu_vfx_dispatches_executed(&self) -> u64 {
        self.gpu_vfx_pool
            .as_ref()
            .map_or(0, VulkanGpuVfxPool::dispatches_executed)
    }

    /// Reads back `[alive_particles, depth_collisions, visible_sprites, spawned_this_frame]`.
    ///
    /// # Errors
    /// Returns [`RhiError`] if no GPU VFX pool is attached or staging synchronization fails.
    pub fn readback_gpu_vfx_counters(&self) -> Result<[u32; 4], RhiError> {
        let Some(ref pool) = self.gpu_vfx_pool else {
            return Err(RhiError::InvalidDescriptorSlot);
        };
        let guard = self.hw.lock().map_err(|_| RhiError::BackendInitFailed)?;
        pool.readback_counters(&guard)
    }

    /// Uploads static bind-pose vertices + bone weights for deformable `mesh_index` once into
    /// persistent GPU memory (`ANIM-003`).
    ///
    /// # Errors
    /// Returns [`RhiError`] if `mesh_index` is invalid, static, or `skin_bind_upload` is full.
    pub fn register_mesh_skin_bind(
        &mut self,
        mesh_index: usize,
        bind_verts: &[GpuBindSkinVertex],
    ) -> Result<(), RhiError> {
        if self.mesh_skin_ranges.contains_key(&mesh_index) {
            return Ok(());
        }
        let Some(slice) = self.mesh_slices.get(mesh_index) else {
            return Err(RhiError::InvalidDescriptorSlot);
        };
        if !slice.deformable || bind_verts.len() != slice.vertex_count as usize {
            return Err(RhiError::InvalidDescriptorSlot);
        }
        let byte_off = (self.skin_bind_cursor as usize) * size_of::<GpuBindSkinVertex>();
        let bytes = as_pod_bytes(bind_verts);
        if byte_off + bytes.len() > self.skin_bind_upload.cap_bytes {
            return Err(RhiError::OutOfDeviceMemory);
        }
        self.skin_bind_upload.write_at(byte_off, bytes);
        let first_bv = self.skin_bind_cursor;
        self.skin_bind_cursor += bind_verts.len() as u32;
        self.mesh_skin_ranges
            .insert(mesh_index, (first_bv, bind_verts.len() as u32));
        Ok(())
    }

    /// Queues a zero-readback inline GPU skinning dispatch for `mesh_index` to run before Pass 0
    /// inside the next [`Self::render_frame`] command buffer (`ANIM-003`).
    ///
    /// # Errors
    /// Returns [`RhiError`] if `mesh_index` is unregistered or `curr_bones` is empty.
    pub fn queue_gpu_skin_dispatch(
        &mut self,
        mesh_index: usize,
        curr_bones: &[[[f32; 4]; 4]],
    ) -> Result<(), RhiError> {
        if !self.has_gpu_skinning()
            || !self.mesh_skin_ranges.contains_key(&mesh_index)
            || curr_bones.is_empty()
        {
            return Err(RhiError::InvalidDescriptorSlot);
        }
        if let Some(existing) = self
            .queued_skin_jobs
            .iter_mut()
            .find(|(idx, _)| *idx == mesh_index)
        {
            existing.1.clear();
            existing.1.extend_from_slice(curr_bones);
        } else {
            self.queued_skin_jobs
                .push((mesh_index, curr_bones.to_vec()));
        }
        Ok(())
    }

    /// Reads back the number of triangles conservatively rejected by temporal `Hi-Z` occlusion
    /// culling during the most recent frame (`REN-M01`).
    ///
    /// # Errors
    /// Returns [`RhiError`] if staging allocation or synchronization fails.
    pub fn readback_occluded_tris(&self) -> Result<u32, RhiError> {
        self.readback_tile_bin_header_word(1)
    }

    /// Reads back the number of `64`-triangle meshlet clusters rejected by GPU frustum + temporal
    /// `Hi-Z` bounding-sphere culling during the most recent frame (`REN-M01`).
    ///
    /// # Errors
    /// Returns [`RhiError`] if staging allocation or synchronization fails.
    pub fn readback_culled_meshlets(&self) -> Result<u32, RhiError> {
        self.readback_tile_bin_header_word(2)
    }

    fn readback_tile_bin_header_word(&self, word_after_num_tiles: u64) -> Result<u32, RhiError> {
        let guard = self.hw.lock().map_err(|_| RhiError::BackendInitFailed)?;
        let num_tiles = u64::from(self.width.div_ceil(16)) * u64::from(self.height.div_ceil(16));
        let counter_off = (num_tiles + word_after_num_tiles) * 4;
        let (stage_b, stage_m) =
            guard.create_host_buffer(16, VK_BUFFER_USAGE_TRANSFER_DST_BIT, None)?;
        // SAFETY: Copies the 4-byte `gModernTileBins[numTiles + 1]` counter to host staging and reads it.
        unsafe {
            let _ = (guard.dev_fns.device_wait_idle)(guard.device);
            let _ = (guard.dev_fns.reset_command_pool)(guard.device, guard.command_pool, 0);
            let begin = VkCommandBufferBeginInfo {
                s_type: STYPE_COMMAND_BUFFER_BEGIN_INFO,
                p_next: null(),
                flags: VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
                p_inheritance_info: null(),
            };
            let _ = (guard.dev_fns.begin_command_buffer)(guard.command_buffer, addr_of!(begin));
            let c0 = VkBufferCopy {
                src_offset: counter_off,
                dst_offset: 0,
                size: 4,
            };
            (guard.dev_fns.cmd_copy_buffer)(
                guard.command_buffer,
                self.modern_tile_bins_buf,
                stage_b,
                1,
                addr_of!(c0),
            );
            let _ = (guard.dev_fns.end_command_buffer)(guard.command_buffer);
            let submit = VkSubmitInfo {
                s_type: STYPE_SUBMIT_INFO,
                p_next: null(),
                wait_semaphore_count: 0,
                p_wait_semaphores: null(),
                p_wait_dst_stage_mask: null(),
                command_buffer_count: 1,
                p_command_buffers: addr_of!(guard.command_buffer),
                signal_semaphore_count: 0,
                p_signal_semaphores: null(),
            };
            let _ = (guard.dev_fns.queue_submit)(guard.queue, 1, addr_of!(submit), 0);
            let _ = (guard.dev_fns.queue_wait_idle)(guard.queue);

            let mut val = 0u32;
            let mut ptr: *mut c_void = null_mut();
            if (guard.dev_fns.map_memory)(guard.device, stage_m, 0, 4, 0, addr_of_mut!(ptr))
                == VK_SUCCESS
                && !ptr.is_null()
            {
                val = *ptr.cast::<u32>();
                (guard.dev_fns.unmap_memory)(guard.device, stage_m);
            }
            (guard.dev_fns.destroy_buffer)(guard.device, stage_b, null());
            (guard.dev_fns.free_memory)(guard.device, stage_m, null());
            Ok(val)
        }
    }

    /// Resizes resolution-dependent `Visibility64`, `Depth`, `Hi-Z`, `UI Bins`, and `Final RGBA`
    /// VRAM buffers in-place without rebuilding meshes, atlases, or compute PSOs.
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
        // SAFETY: Waits for in-flight submissions once on resize before replacing resolution-dependent buffers.
        unsafe {
            let _ = (guard.dev_fns.device_wait_idle)(guard.device);
            for (buf, mem) in [
                (&mut self.depth_buf, &mut self.depth_mem),
                (&mut self.vis64_buf, &mut self.vis64_mem),
                (&mut self.hiz_buf, &mut self.hiz_mem),
                (
                    &mut self.modern_tile_bins_buf,
                    &mut self.modern_tile_bins_mem,
                ),
                (&mut self.ui_bins_buf, &mut self.ui_bins_mem),
                (&mut self.final_rgba_buf, &mut self.final_rgba_mem),
                (&mut self.scaled_rgba_buf, &mut self.scaled_rgba_mem),
                (&mut self.readback_stage_buf, &mut self.readback_stage_mem),
            ] {
                if *buf != 0 {
                    (guard.dev_fns.destroy_buffer)(guard.device, *buf, null());
                    *buf = 0;
                }
                if *mem != 0 {
                    (guard.dev_fns.free_memory)(guard.device, *mem, null());
                    *mem = 0;
                }
            }
        }
        self.width = 0;
        self.height = 0;
        self.prev_hiz_ready = false;
        let pixel_count = u64::from(new_width) * u64::from(new_height);
        let half_count = u64::from(new_width.max(2) >> 1) * u64::from(new_height.max(2) >> 1);
        self.depth_size = (pixel_count * 4).max(16);
        self.vis64_size = (pixel_count * 8).max(16);
        self.hiz_size = (half_count * 4).max(16);
        self.modern_tile_bins_size = modern_tile_bins_byte_size(new_width, new_height);
        let tiles_x = u64::from(new_width.div_ceil(16));
        let tiles_y = u64::from(new_height.div_ceil(16));
        self.ui_bins_size = (tiles_x * tiles_y * 64 * 4).max(256);
        self.final_rgba_size = (pixel_count * 4).max(16);

        let dev_rw = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
            | VK_BUFFER_USAGE_TRANSFER_SRC_BIT
            | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        (self.depth_buf, self.depth_mem) =
            guard.create_device_local_buffer(self.depth_size, dev_rw, None, false)?;
        (self.vis64_buf, self.vis64_mem) =
            guard.create_device_local_buffer(self.vis64_size, dev_rw, None, false)?;
        (self.hiz_buf, self.hiz_mem) =
            guard.create_device_local_buffer(self.hiz_size, dev_rw, None, false)?;
        (self.modern_tile_bins_buf, self.modern_tile_bins_mem) = guard.create_device_local_buffer(
            self.modern_tile_bins_size,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            None,
            false,
        )?;
        (self.ui_bins_buf, self.ui_bins_mem) = guard.create_device_local_buffer(
            self.ui_bins_size,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            None,
            false,
        )?;
        (self.final_rgba_buf, self.final_rgba_mem) =
            guard.create_device_local_buffer(self.final_rgba_size, dev_rw, None, false)?;
        (self.scaled_rgba_buf, self.scaled_rgba_mem) = guard.create_device_local_buffer(
            self.final_rgba_size,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            None,
            false,
        )?;
        (self.readback_stage_buf, self.readback_stage_mem) = guard.create_host_buffer(
            self.final_rgba_size,
            VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            None,
        )?;
        let needed_overlay_cap = MAX_MODERN_OVERLAY_BYTES
            .max(32usize.saturating_add((new_width as usize) * (new_height as usize) * 4));
        for slot in &mut self.ring_slots {
            slot.in_flight_timeline = 0;
            slot.query_ready = false;
            if needed_overlay_cap > slot.overlay_upload.cap_bytes {
                let new_ov = create_persistent_upload(
                    &guard,
                    needed_overlay_cap,
                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                )?;
                let old_ov = std::mem::replace(&mut slot.overlay_upload, new_ov);
                // SAFETY: `device_wait_idle` completed above; safe to unmap & free old overlay buffer.
                unsafe {
                    if old_ov.mapped_addr != 0 {
                        (guard.dev_fns.unmap_memory)(guard.device, old_ov.mem);
                    }
                    if old_ov.buf != 0 {
                        (guard.dev_fns.destroy_buffer)(guard.device, old_ov.buf, null());
                    }
                    if old_ov.mem != 0 {
                        (guard.dev_fns.free_memory)(guard.device, old_ov.mem, null());
                    }
                }
            }
            for (rb, rm) in slot.retired_stream_buffers.drain(..) {
                // SAFETY: `device_wait_idle` completed above; frees retired streaming staging buffers.
                unsafe {
                    if rb != 0 {
                        (guard.dev_fns.destroy_buffer)(guard.device, rb, null());
                    }
                    if rm != 0 {
                        (guard.dev_fns.free_memory)(guard.device, rm, null());
                    }
                }
            }
        }
        self.width = new_width;
        self.height = new_height;
        self.resizes_executed += 1;
        let vfx_att = self.vfx_attachments();
        if let Some(ref mut vfx) = self.gpu_vfx_pool {
            vfx.resize_and_rebind(&guard, &vfx_att)?;
        }
        if let Some(ref mut dfv) = self.decal_fog_vsm {
            dfv.rebind_attachments(
                &guard,
                self.width,
                self.height,
                self.depth_buf,
                self.depth_size,
                [
                    self.ring_slots[0].lights_upload.buf,
                    self.ring_slots[1].lights_upload.buf,
                ],
                self.ring_slots[0].lights_upload.cap_bytes as u64,
                self.pbr_atlas_view,
                self.pbr_atlas_sampler,
                self.final_rgba_buf,
                self.final_rgba_size,
            );
        }
        drop(guard);
        self.write_all_ring_descriptors()
    }

    /// Reads back ONLY the single `8`-byte `Visibility64` sample at `(px_x, px_y)` and resolves
    /// its exact instance `selection_id` (`custom_id`, or `0` on sky/miss) (`TOOL-003`).
    ///
    /// # Errors
    /// Returns [`RhiError`] if staging allocation or synchronization fails.
    pub fn pick_selection_id_at_px(&self, px_x: u32, px_y: u32) -> Result<u32, RhiError> {
        if self.width == 0 || self.height == 0 {
            return Ok(0);
        }
        let scale = if self.fsr_pso.is_some() && self.render_scale < 0.999 {
            self.render_scale
        } else {
            1.0
        };
        let rw = (((self.width as f32) * scale).round() as u32).clamp(1, self.width);
        let rh = (((self.height as f32) * scale).round() as u32).clamp(1, self.height);
        let sx = ((px_x.min(self.width - 1) * rw) / self.width).min(rw - 1);
        let sy = ((px_y.min(self.height - 1) * rh) / self.height).min(rh - 1);
        let byte_off = u64::from(sy * rw + sx) * 8;
        if byte_off + 8 > self.vis64_size {
            return Ok(0);
        }

        let guard = self.hw.lock().map_err(|_| RhiError::BackendInitFailed)?;
        let (stage_b, stage_m) =
            guard.create_host_buffer(16, VK_BUFFER_USAGE_TRANSFER_DST_BIT, None)?;
        // SAFETY: Copies 8 bytes (`1` `Visibility64` pixel) from `vis64_buf` to `stage_b` and reads `draw_tri_plus1`.
        let tri_plus1 = unsafe {
            let _ = (guard.dev_fns.device_wait_idle)(guard.device);
            let _ = (guard.dev_fns.reset_command_pool)(guard.device, guard.command_pool, 0);
            let begin = VkCommandBufferBeginInfo {
                s_type: STYPE_COMMAND_BUFFER_BEGIN_INFO,
                p_next: null(),
                flags: VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
                p_inheritance_info: null(),
            };
            let _ = (guard.dev_fns.begin_command_buffer)(guard.command_buffer, addr_of!(begin));
            let c0 = VkBufferCopy {
                src_offset: byte_off,
                dst_offset: 0,
                size: 8,
            };
            (guard.dev_fns.cmd_copy_buffer)(
                guard.command_buffer,
                self.vis64_buf,
                stage_b,
                1,
                addr_of!(c0),
            );
            let _ = (guard.dev_fns.end_command_buffer)(guard.command_buffer);
            let submit = VkSubmitInfo {
                s_type: STYPE_SUBMIT_INFO,
                p_next: null(),
                wait_semaphore_count: 0,
                p_wait_semaphores: null(),
                p_wait_dst_stage_mask: null(),
                command_buffer_count: 1,
                p_command_buffers: addr_of!(guard.command_buffer),
                signal_semaphore_count: 0,
                p_signal_semaphores: null(),
            };
            let _ = (guard.dev_fns.queue_submit)(guard.queue, 1, addr_of!(submit), 0);
            let _ = (guard.dev_fns.queue_wait_idle)(guard.queue);
            let mut word0 = 0u32;
            let mut ptr: *mut c_void = null_mut();
            if (guard.dev_fns.map_memory)(guard.device, stage_m, 0, 8, 0, addr_of_mut!(ptr))
                == VK_SUCCESS
                && !ptr.is_null()
            {
                word0 = *ptr.cast::<u32>();
                (guard.dev_fns.unmap_memory)(guard.device, stage_m);
            }
            (guard.dev_fns.destroy_buffer)(guard.device, stage_b, null());
            (guard.dev_fns.free_memory)(guard.device, stage_m, null());
            word0
        };
        drop(guard);

        if tri_plus1 == 0 {
            return Ok(0);
        }
        let job_idx = ((tri_plus1 - 1) >> 6) as usize;
        let Some(&[inst_idx, _]) = self.meshlet_jobs_scratch.get(job_idx) else {
            return Ok(0);
        };
        Ok(self
            .last_instance_custom_ids
            .get(inst_idx as usize)
            .copied()
            .unwrap_or(0))
    }

    /// Reads back `(vis64_nonzero_pixels, hiz_mip1_floats)` from the most recent rendered frame.
    ///
    /// # Errors
    /// Returns [`RhiError`] if staging allocation or readback synchronization fails.
    pub fn readback_vis64_and_hiz(&self) -> Result<(usize, Vec<f32>), RhiError> {
        let guard = self.hw.lock().map_err(|_| RhiError::BackendInitFailed)?;
        let (vis_stage_b, vis_stage_m) =
            guard.create_host_buffer(self.vis64_size, VK_BUFFER_USAGE_TRANSFER_DST_BIT, None)?;
        let (hiz_stage_b, hiz_stage_m) =
            guard.create_host_buffer(self.hiz_size, VK_BUFFER_USAGE_TRANSFER_DST_BIT, None)?;

        // SAFETY: Copies `vis64_buf` and `hiz_buf` to temporary host buffers, waits idle, reads, and frees them.
        unsafe {
            let _ = (guard.dev_fns.device_wait_idle)(guard.device);
            let _ = (guard.dev_fns.reset_command_pool)(guard.device, guard.command_pool, 0);
            let begin = VkCommandBufferBeginInfo {
                s_type: STYPE_COMMAND_BUFFER_BEGIN_INFO,
                p_next: null(),
                flags: VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
                p_inheritance_info: null(),
            };
            let _ = (guard.dev_fns.begin_command_buffer)(guard.command_buffer, addr_of!(begin));
            let c0 = VkBufferCopy {
                src_offset: 0,
                dst_offset: 0,
                size: self.vis64_size,
            };
            let c1 = VkBufferCopy {
                src_offset: 0,
                dst_offset: 0,
                size: self.hiz_size,
            };
            (guard.dev_fns.cmd_copy_buffer)(
                guard.command_buffer,
                self.vis64_buf,
                vis_stage_b,
                1,
                addr_of!(c0),
            );
            (guard.dev_fns.cmd_copy_buffer)(
                guard.command_buffer,
                self.hiz_buf,
                hiz_stage_b,
                1,
                addr_of!(c1),
            );
            let _ = (guard.dev_fns.end_command_buffer)(guard.command_buffer);
            let submit = VkSubmitInfo {
                s_type: STYPE_SUBMIT_INFO,
                p_next: null(),
                wait_semaphore_count: 0,
                p_wait_semaphores: null(),
                p_wait_dst_stage_mask: null(),
                command_buffer_count: 1,
                p_command_buffers: addr_of!(guard.command_buffer),
                signal_semaphore_count: 0,
                p_signal_semaphores: null(),
            };
            let _ = (guard.dev_fns.queue_submit)(guard.queue, 1, addr_of!(submit), 0);
            let _ = (guard.dev_fns.queue_wait_idle)(guard.queue);

            let vis_px = (self.vis64_size / 8) as usize;
            let mut vis_words = vec![[0u32; 2]; vis_px];
            let mut p0: *mut c_void = null_mut();
            if (guard.dev_fns.map_memory)(
                guard.device,
                vis_stage_m,
                0,
                self.vis64_size,
                0,
                addr_of_mut!(p0),
            ) == VK_SUCCESS
                && !p0.is_null()
            {
                copy_nonoverlapping(p0.cast::<[u32; 2]>(), vis_words.as_mut_ptr(), vis_px);
                (guard.dev_fns.unmap_memory)(guard.device, vis_stage_m);
            }

            let hiz_cnt = (self.hiz_size / 4) as usize;
            let mut hiz_vals = vec![0.0f32; hiz_cnt];
            let mut p1: *mut c_void = null_mut();
            if (guard.dev_fns.map_memory)(
                guard.device,
                hiz_stage_m,
                0,
                self.hiz_size,
                0,
                addr_of_mut!(p1),
            ) == VK_SUCCESS
                && !p1.is_null()
            {
                copy_nonoverlapping(p1.cast::<f32>(), hiz_vals.as_mut_ptr(), hiz_cnt);
                (guard.dev_fns.unmap_memory)(guard.device, hiz_stage_m);
            }

            (guard.dev_fns.destroy_buffer)(guard.device, vis_stage_b, null());
            (guard.dev_fns.free_memory)(guard.device, vis_stage_m, null());
            (guard.dev_fns.destroy_buffer)(guard.device, hiz_stage_b, null());
            (guard.dev_fns.free_memory)(guard.device, hiz_stage_m, null());

            let nonzero = vis_words.iter().filter(|w| w[0] != 0).count();
            Ok((nonzero, hiz_vals))
        }
    }
}
