use std::mem::size_of;

use monorok_rhi::{
    GpuAnomalyGust, GpuBindSkinVertex, GpuFogVolume, GpuFoliageBindVertex, RhiError,
    MAX_GPU_FOG_VOLUMES,
};

use crate::vk_common::compile_cached_pso;

use super::super::aaa_passes::{
    DualKawaseBloomState, FoliageWindGpuState, QueuedFoliageWindJob, RtFroxelFogState,
};
use super::super::types::{sbo_binding, QueuedGpuSkinJob};
use super::super::VulkanRenderer;
use super::rt_descriptor_bindings;

impl VulkanRenderer {
    /// Compiles and attaches `csBuildClusteredLightGrid` (`16 × 9 × 24` 3D clustered frustum light culling).
    ///
    /// # Errors
    /// Returns [`RhiError`] if SPIR-V compilation fails.
    pub fn enable_clustered_light_grid(&mut self, cluster_spirv: &[u8]) -> Result<(), RhiError> {
        let rt_bindings = rt_descriptor_bindings();
        let guard = self.hw.lock().map_err(|_| RhiError::BackendInitFailed)?;
        let pso = compile_cached_pso(
            &guard,
            cluster_spirv,
            "csBuildClusteredLightGrid",
            &rt_bindings,
        )?;
        drop(guard);
        self.cluster_light_pso = Some(pso);
        Ok(())
    }

    /// Compiles and attaches `csGenerateSkyLut` (unified `64×32` per-frame equirectangular Sky LUT).
    ///
    /// # Errors
    /// Returns [`RhiError`] if SPIR-V compilation fails.
    pub fn enable_sky_lut(&mut self, sky_lut_spirv: &[u8]) -> Result<(), RhiError> {
        let rt_bindings = rt_descriptor_bindings();
        let guard = self.hw.lock().map_err(|_| RhiError::BackendInitFailed)?;
        let pso = compile_cached_pso(&guard, sky_lut_spirv, "csGenerateSkyLut", &rt_bindings)?;
        drop(guard);
        self.sky_lut_pso = Some(pso);
        Ok(())
    }

    #[must_use]
    pub const fn has_sky_lut(&self) -> bool {
        self.sky_lut_pso.is_some()
    }

    /// Compiles and attaches `csSvgfTemporalReproject` (1-sample/thread split temporal pass
    /// eliminating the 4× redundant temporal work inside the `16×16` LDS À-Trous halo).
    ///
    /// # Errors
    /// Returns [`RhiError`] if SPIR-V compilation fails.
    pub fn enable_temporal_reproject(&mut self, temporal_spirv: &[u8]) -> Result<(), RhiError> {
        let post_bindings = [
            sbo_binding(0),
            sbo_binding(1),
            sbo_binding(2),
            sbo_binding(3),
            sbo_binding(4),
            sbo_binding(5),
            sbo_binding(6),
            sbo_binding(7),
            sbo_binding(8),
            sbo_binding(9),
        ];
        let guard = self.hw.lock().map_err(|_| RhiError::BackendInitFailed)?;
        let pso = compile_cached_pso(
            &guard,
            temporal_spirv,
            "csSvgfTemporalReproject",
            &post_bindings,
        )?;
        drop(guard);
        self.temporal_reproject_pso = Some(pso);
        Ok(())
    }

    #[must_use]
    pub const fn has_temporal_reproject(&self) -> bool {
        self.temporal_reproject_pso.is_some()
    }

    /// Compiles and attaches hardware-ray-shadowed temporal `80×45×48` 3D Froxel Volumetric Fog
    /// (`csInjectAndTemporalFroxelFogRt` + `csMarchFroxelRayTransmittance`) composited in linear
    /// HDR pre-tonemap inside Pass 2B.
    ///
    /// # Errors
    /// Returns [`RhiError`] if SPIR-V compilation or VRAM allocation fails.
    pub fn enable_rt_froxel_fog(
        &mut self,
        inject_rt_spirv: &[u8],
        march_spirv: &[u8],
    ) -> Result<(), RhiError> {
        if self.ring_slots.len() < 2 {
            return Err(RhiError::BackendInitFailed);
        }
        let guard = self.hw.lock().map_err(|_| RhiError::BackendInitFailed)?;
        if let Some(mut old) = self.rt_froxel_fog.take() {
            // SAFETY: Waits for GPU idle before destroying a replaced froxel fog state.
            unsafe {
                let _ = (guard.dev_fns.device_wait_idle)(guard.device);
                old.destroy(&guard);
            }
        }
        let tlas_slots = [self.ring_slots[0].tlas, self.ring_slots[1].tlas];
        let lights_bufs = [
            self.ring_slots[0].lights_upload.buf,
            self.ring_slots[1].lights_upload.buf,
        ];
        let lights_cap = self.ring_slots[0].lights_upload.cap_bytes as u64;
        let state = RtFroxelFogState::create(
            &guard,
            inject_rt_spirv,
            march_spirv,
            tlas_slots,
            lights_bufs,
            lights_cap,
        )?;
        drop(guard);
        self.rt_froxel_fog = Some(state);
        self.desc_epoch = self.desc_epoch.wrapping_add(1);
        Ok(())
    }

    #[must_use]
    pub const fn has_rt_froxel_fog(&self) -> bool {
        self.rt_froxel_fog.is_some()
    }

    /// Updates active localized volumetric fog volumes (`GpuFogVolume`) for RT Froxel Fog.
    pub fn set_fog_volumes(&mut self, volumes: &[GpuFogVolume]) {
        if let Some(ref mut fog) = self.rt_froxel_fog {
            fog.fog_volumes.clear();
            let capped = volumes.len().min(MAX_GPU_FOG_VOLUMES);
            fog.fog_volumes.extend_from_slice(&volumes[..capped]);
        }
    }

    #[must_use]
    pub fn fog_volumes(&self) -> &[GpuFogVolume] {
        self.rt_froxel_fog
            .as_ref()
            .map_or(&[], |f| f.fog_volumes.as_slice())
    }

    /// Compiles and attaches the 5-Mip Physically Based Karis + Dual-Kawase HDR Bloom Pyramid
    /// (`csBloomDownsampleKaris` + `csBloomUpsampleDualKawase`).
    ///
    /// # Errors
    /// Returns [`RhiError`] if SPIR-V compilation or VRAM allocation fails.
    pub fn enable_dual_kawase_bloom(
        &mut self,
        down_spirv: &[u8],
        up_spirv: &[u8],
    ) -> Result<(), RhiError> {
        let guard = self.hw.lock().map_err(|_| RhiError::BackendInitFailed)?;
        if let Some(mut old) = self.dual_kawase_bloom.take() {
            // SAFETY: Waits for GPU idle before destroying a replaced bloom pyramid.
            unsafe {
                let _ = (guard.dev_fns.device_wait_idle)(guard.device);
                old.destroy(&guard);
            }
        }
        let state = DualKawaseBloomState::create(
            &guard,
            down_spirv,
            up_spirv,
            self.width,
            self.height,
            self.gbuffer_buf,
            self.gbuffer_size,
            self.atrous_buf,
            self.atrous_size,
        )?;
        drop(guard);
        self.dual_kawase_bloom = Some(state);
        self.desc_epoch = self.desc_epoch.wrapping_add(1);
        Ok(())
    }

    #[must_use]
    pub const fn has_dual_kawase_bloom(&self) -> bool {
        self.dual_kawase_bloom.is_some()
    }

    /// Compiles and attaches `csDeformFoliageWind` for GPU-compute foliage & grass wind
    /// deformation with exact `currPos`/`prevPos` SVGF motion vectors and batched BLAS refit.
    ///
    /// # Errors
    /// Returns [`RhiError`] if SPIR-V compilation or buffer allocation fails.
    pub fn enable_foliage_wind(&mut self, wind_spirv: &[u8]) -> Result<(), RhiError> {
        if self.deform_gpu_pos_buf == 0 || self.deform_gpu_pos_cap == 0 {
            return Err(RhiError::OutOfDeviceMemory);
        }
        let guard = self.hw.lock().map_err(|_| RhiError::BackendInitFailed)?;
        if let Some(mut old) = self.foliage_wind.take() {
            // SAFETY: Waits for GPU idle before destroying a replaced foliage wind state.
            unsafe {
                let _ = (guard.dev_fns.device_wait_idle)(guard.device);
                old.destroy(&guard);
            }
        }
        let bind_cap = (self.deform_gpu_pos_cap as usize / 12)
            .saturating_mul(size_of::<GpuFoliageBindVertex>())
            .max(64 * 1024);
        let state = FoliageWindGpuState::create(
            &guard,
            wind_spirv,
            self.verts_buf,
            self.verts_size,
            self.deform_gpu_pos_buf,
            self.deform_gpu_pos_cap,
            bind_cap,
        )?;
        drop(guard);
        self.foliage_wind = Some(state);
        Ok(())
    }

    #[must_use]
    pub const fn has_foliage_wind(&self) -> bool {
        self.foliage_wind.is_some() && self.deform_gpu_pos_buf != 0
    }

    /// Uploads bind-pose foliage vertices (`position`, `normal`, `uv`, `bend_weight`, `packed_color`)
    /// once into GPU memory for deformable `mesh_index`.
    ///
    /// # Errors
    /// Returns [`RhiError`] if `mesh_index` is invalid, static, or bind buffer is full.
    pub fn register_foliage_wind_mesh(
        &mut self,
        mesh_index: usize,
        bind_verts: &[GpuFoliageBindVertex],
    ) -> Result<(), RhiError> {
        let Some(entry) = self.blas_entries.get(mesh_index) else {
            return Err(RhiError::InvalidDescriptorSlot);
        };
        if !entry.deformable {
            return Err(RhiError::InvalidDescriptorSlot);
        }
        let v_count = entry.vertex_count;
        let Some(ref mut fw) = self.foliage_wind else {
            return Err(RhiError::OutOfDeviceMemory);
        };
        fw.register_mesh(mesh_index, v_count, bind_verts)
    }

    /// Sets active localized anomaly/vortex wind gust centers (up to 16) for `csDeformFoliageWind`.
    pub fn set_anomaly_gusts(&mut self, gusts: &[GpuAnomalyGust]) {
        if let Some(ref mut fw) = self.foliage_wind {
            fw.anomaly_gusts.clear();
            fw.anomaly_gusts
                .extend_from_slice(&gusts[..gusts.len().min(16)]);
        }
    }

    /// Queues an inline GPU compute foliage wind + batched BLAS refit dispatch for `mesh_index`.
    ///
    /// # Errors
    /// Returns [`RhiError::InvalidDescriptorSlot`] if foliage wind is not enabled or `mesh_index` is unregistered.
    #[allow(clippy::too_many_arguments)]
    pub fn queue_foliage_wind_dispatch(
        &mut self,
        mesh_index: usize,
        wind_vel: [f32; 2],
        curr_time: f32,
        prev_time: f32,
        gust_strength: f32,
        stiffness: f32,
        mesh_phase: f32,
        bend_scale: f32,
    ) -> Result<(), RhiError> {
        let Some(ref mut fw) = self.foliage_wind else {
            return Err(RhiError::InvalidDescriptorSlot);
        };
        if !fw.has_mesh(mesh_index) {
            return Err(RhiError::InvalidDescriptorSlot);
        }
        if let Some(existing) = fw
            .queued_jobs
            .iter_mut()
            .find(|j| j.mesh_index == mesh_index)
        {
            existing.wind_vel = wind_vel;
            existing.curr_time = curr_time;
            existing.prev_time = prev_time;
            existing.gust_strength = gust_strength;
            existing.stiffness = stiffness;
            existing.mesh_phase = mesh_phase;
            existing.bend_scale = bend_scale;
        } else {
            fw.queued_jobs.push(QueuedFoliageWindJob {
                mesh_index,
                wind_vel,
                curr_time,
                prev_time,
                gust_strength,
                stiffness,
                mesh_phase,
                bend_scale,
            });
        }
        Ok(())
    }

    /// Overrides surface rain wetness (`0.0..=1.0`, or `< 0.0` for auto from `weather_mode`)
    /// and puddle coverage (`0.0..=1.0`, or `< 0.0` for auto).
    pub fn set_rain_wetness_overrides(&mut self, rain_wetness: f32, puddle_coverage: f32) {
        self.rain_wetness_override = rain_wetness;
        self.puddle_coverage_override = puddle_coverage;
    }

    /// Compiles and attaches `csSkinVerticesBatch` for inline zero-readback GPU skeletal skinning.
    ///
    /// # Errors
    /// Returns [`RhiError`] if SPIR-V compilation fails.
    pub fn enable_gpu_skinning(&mut self, skin_batch_spirv: &[u8]) -> Result<(), RhiError> {
        let skin_bindings = [
            sbo_binding(0),
            sbo_binding(1),
            sbo_binding(2),
            sbo_binding(3),
            sbo_binding(4),
            sbo_binding(5),
        ];
        let guard = self.hw.lock().map_err(|_| RhiError::BackendInitFailed)?;
        let pso = compile_cached_pso(
            &guard,
            skin_batch_spirv,
            "csSkinVerticesBatch",
            &skin_bindings,
        )?;
        drop(guard);
        self.skin_pso = Some(pso);
        Ok(())
    }

    #[must_use]
    pub const fn has_gpu_skinning(&self) -> bool {
        self.skin_pso.is_some() && self.skin_bind_upload.is_some() && self.deform_gpu_pos_buf != 0
    }

    /// Compiles and attaches `csFsrEasuRcasUpscale` (`shaders/temporal_upscale_fsr.slang`) for
    /// zero-reallocation dynamic sub-native 3D upsampling (`REN-H06`).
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

    /// Sets the dynamic 3D render resolution scale (`0.50..=1.0`) and `RCAS` sharpness (`0.0..=1.0`)
    /// with **zero** `vkDeviceWaitIdle` or VRAM reallocations (`REN-H06`).
    pub fn set_render_scale(&mut self, scale: f32, sharpness: f32) {
        self.render_scale = scale.clamp(0.50, 1.0);
        self.fsr_sharpness = sharpness.clamp(0.0, 1.0);
    }

    #[must_use]
    pub const fn render_scale(&self) -> f32 {
        self.render_scale
    }

    /// Uploads static bind-pose vertices + bone weights for deformable `mesh_index` once into
    /// persistent GPU memory so subsequent frames stream only compact `4×4` bone palettes.
    ///
    /// # Errors
    /// Returns [`RhiError`] if `mesh_index` is invalid or `skin_bind_upload` is full.
    pub fn register_mesh_skin_bind(
        &mut self,
        mesh_index: usize,
        bind_verts: &[GpuBindSkinVertex],
    ) -> Result<(), RhiError> {
        if self.mesh_skin_ranges.contains_key(&mesh_index) {
            return Ok(());
        }
        let Some(entry) = self.blas_entries.get(mesh_index) else {
            return Err(RhiError::InvalidDescriptorSlot);
        };
        if !entry.deformable || bind_verts.len() != entry.vertex_count as usize {
            return Err(RhiError::InvalidDescriptorSlot);
        }
        let Some(ref bind_up) = self.skin_bind_upload else {
            return Err(RhiError::OutOfDeviceMemory);
        };
        let byte_off = (self.skin_bind_cursor as usize) * size_of::<GpuBindSkinVertex>();
        let byte_len = std::mem::size_of_val(bind_verts);
        if byte_off + byte_len > bind_up.cap_bytes {
            return Err(RhiError::OutOfDeviceMemory);
        }
        // SAFETY: `GpuBindSkinVertex` is a 64-byte `#[repr(C, align(16))]` POD struct.
        let bytes =
            unsafe { std::slice::from_raw_parts(bind_verts.as_ptr().cast::<u8>(), byte_len) };
        bind_up.write_at(byte_off, bytes);
        let first_bv = self.skin_bind_cursor;
        self.skin_bind_cursor += bind_verts.len() as u32;
        self.mesh_skin_ranges
            .insert(mesh_index, (first_bv, bind_verts.len() as u32));
        Ok(())
    }

    /// Queues an inline GPU compute skinning + `BLAS` refit job for `mesh_index` to execute in
    /// the next [`Self::render_frame`] command buffer with zero CPU vertex loops or readbacks.
    ///
    /// # Errors
    /// Returns [`RhiError`] if `mesh_index` has no registered bind buffer or bone palettes are invalid.
    pub fn queue_gpu_skin_dispatch(
        &mut self,
        mesh_index: usize,
        curr_bones: &[[[f32; 4]; 4]],
        prev_bones: &[[[f32; 4]; 4]],
    ) -> Result<(), RhiError> {
        if !self.has_gpu_skinning()
            || !self.mesh_skin_ranges.contains_key(&mesh_index)
            || curr_bones.is_empty()
            || prev_bones.len() != curr_bones.len()
        {
            return Err(RhiError::InvalidDescriptorSlot);
        }
        if let Some(existing) = self
            .queued_gpu_skin_jobs
            .iter_mut()
            .find(|j| j.mesh_index == mesh_index)
        {
            existing.curr_bones.clear();
            existing.curr_bones.extend_from_slice(curr_bones);
            existing.prev_bones.clear();
            existing.prev_bones.extend_from_slice(prev_bones);
        } else {
            self.queued_gpu_skin_jobs.push(QueuedGpuSkinJob {
                mesh_index,
                curr_bones: curr_bones.to_vec(),
                prev_bones: prev_bones.to_vec(),
            });
        }
        Ok(())
    }
}
