//! Persistent DirectX 12 Ultimate + DXR 1.1 GPU pipeline cache (`Dx12PersistentGpuCache`)
//! providing cross-backend hardware ray-tracing parity (`GPU-002`).

#[cfg(all(feature = "backend-dx12", feature = "shaders", target_os = "windows"))]
use crate::frustum_cull::transform_local_sphere;
#[cfg(all(feature = "backend-dx12", feature = "shaders", target_os = "windows"))]
use crate::gpu_runtime::{engine_shaders_dir, FrameOutcome};

#[cfg(all(feature = "backend-dx12", feature = "shaders", target_os = "windows"))]
enum Dx12StoreRef<'a> {
    Shared(&'a monorok_scene::EngineAssetStore),
    Mut(&'a mut monorok_scene::EngineAssetStore),
}

#[cfg(all(feature = "backend-dx12", feature = "shaders", target_os = "windows"))]
impl Dx12StoreRef<'_> {
    const fn as_ref(&self) -> &monorok_scene::EngineAssetStore {
        match self {
            Self::Shared(s) => s,
            Self::Mut(s) => s,
        }
    }
}

/// Persistent DirectX 12 Ultimate + DXR 1.1 renderer GPU pipeline cache (`Dx12Renderer` + SM 6.6 `DXIL`)
/// providing cross-backend renderer hardware ray-tracing parity with `WindowedPersistentGpuCache` (`GPU-002`).
#[cfg(all(feature = "backend-dx12", feature = "shaders", target_os = "windows"))]
pub struct Dx12PersistentGpuCache {
    dxil_bytecode: Option<Vec<u8>>,
    fsr_dxil_bytecode: Option<Vec<u8>>,
    ui_dxil_bytecode: Option<Vec<u8>>,
    vfx_dxil_bytecodes: Option<[Vec<u8>; 3]>,
    msdf_atlas_w: u32,
    msdf_atlas_h: u32,
    msdf_atlas_rgba: Vec<u8>,
    msdf_atlas: monorok_2d::MsdfGlyphAtlas,
    pipeline: Option<monorok_rhi_dx12::Dx12Renderer>,
    mesh_id_to_slot: std::collections::BTreeMap<u32, u32>,
    mesh_id_meta: std::collections::BTreeMap<u32, (usize, usize)>,
    tex_uploaded_count: usize,
    ui_tex_uploaded_count: usize,
    instances_scratch: Vec<monorok_rhi_dx12::GpuRtMeshInstance>,
    lights_scratch: Vec<monorok_rhi_dx12::GpuPunctualLight>,
    materials_scratch: Vec<monorok_rhi_dx12::GpuMaterial>,
    ui_quads_scratch: Vec<monorok_2d::GpuUiQuadCmd>,
    ui_glyphs_scratch: Vec<monorok_2d::GpuMsdfGlyphCmd>,
    ui_quads_bytes_scratch: Vec<u8>,
    ui_glyphs_bytes_scratch: Vec<u8>,
    dirty_ids_scratch: Vec<u32>,
    gpu_vfx_cmds_scratch: Vec<monorok_rhi_dx12::GpuVfxEmitterCmd>,
    prev_view_proj: Option<monorok_math::Mat4>,
    prev_time_seconds: Option<f32>,
    direct_instances_scratch: Vec<monorok_scene::DirectGpuInstanceDesc>,
    built_generation: u64,
    built_extent: (u32, u32),
}

#[cfg(all(feature = "backend-dx12", feature = "shaders", target_os = "windows"))]
impl std::fmt::Debug for Dx12PersistentGpuCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Dx12PersistentGpuCache")
            .field("has_pipeline", &self.pipeline.is_some())
            .field("built_generation", &self.built_generation)
            .field("built_extent", &self.built_extent)
            .finish_non_exhaustive()
    }
}

#[cfg(all(feature = "backend-dx12", feature = "shaders", target_os = "windows"))]
fn compile_dxil_entry(
    sc: &mut monorok_shader::SlangCompiler,
    shaders_dir: &std::path::Path,
    file_name: &str,
    entry: &str,
) -> Option<Vec<u8>> {
    let path = shaders_dir.join(file_name);
    path.is_file()
        .then(|| {
            sc.compile_file(
                &path,
                Some(shaders_dir),
                entry,
                monorok_shader::ShaderStage::Compute,
                monorok_shader::ShaderTarget::DxilSm6_6,
            )
            .ok()
            .map(|c| c.bytecode)
        })
        .flatten()
}

#[cfg(all(feature = "backend-dx12", feature = "shaders", target_os = "windows"))]
impl Dx12PersistentGpuCache {
    #[must_use]
    pub fn initialize(dx12_gpu: &monorok_rhi_dx12::Dx12Device) -> Self {
        const DX12_CACHE_DRIVER_TAG: u32 = 0xD3D1_2660;
        let mut sc = monorok_shader::SlangCompiler::discover_fast();
        let shaders_dir = engine_shaders_dir();
        let has_rt = monorok_rhi::GraphicsDevice::capabilities(dx12_gpu).hardware_ray_tracing;
        let (vendor_id, device_id) = dx12_gpu.pci_ids();
        let disk_cache_dir = monorok_shader::user_private_shader_cache_dir();
        let _ = sc.load_disk_cache(&disk_cache_dir, vendor_id, device_id, DX12_CACHE_DRIVER_TAG);
        let hits_before = sc.cache_hits();

        let (dxil_bytecode, ui_dxil_bytecode, fsr_dxil_bytecode, vfx_dxil_bytecodes) =
            if has_rt && sc.is_available() {
                let rt = compile_dxil_entry(
                    &mut sc,
                    &shaders_dir,
                    "dx12_rt.slang",
                    "csDx12PrimaryPbrGiPost",
                );
                let ui = compile_dxil_entry(
                    &mut sc,
                    &shaders_dir,
                    "dx12_ui_composite.slang",
                    "csDx12CompositeUiAndMsdf",
                );
                let fsr = compile_dxil_entry(
                    &mut sc,
                    &shaders_dir,
                    "temporal_upscale_fsr.slang",
                    "csFsrEasuRcasUpscale",
                );
                let vfx = match (
                    compile_dxil_entry(
                        &mut sc,
                        &shaders_dir,
                        "dx12_vfx_indirect.slang",
                        "csDx12ClearVfxTiles",
                    ),
                    compile_dxil_entry(
                        &mut sc,
                        &shaders_dir,
                        "dx12_vfx_indirect.slang",
                        "csDx12StepAndBinVfxParticles",
                    ),
                    compile_dxil_entry(
                        &mut sc,
                        &shaders_dir,
                        "dx12_vfx_indirect.slang",
                        "csDx12CompositeVfxTiles",
                    ),
                ) {
                    (Some(a), Some(b), Some(c)) => Some([a, b, c]),
                    _ => None,
                };
                (rt, ui, fsr, vfx)
            } else {
                (None, None, None, None)
            };

        if dxil_bytecode.is_some() && sc.cache_hits().saturating_sub(hits_before) < 6 {
            let _ =
                sc.save_disk_cache(&disk_cache_dir, vendor_id, device_id, DX12_CACHE_DRIVER_TAG);
        }

        let msdf_atlas = monorok_2d::build_default_msdf_atlas(48, 6.0);
        let msdf_atlas_rgba = msdf_atlas.to_rgba8_bytes();
        let (msdf_atlas_w, msdf_atlas_h) = (msdf_atlas.width, msdf_atlas.height);
        Self {
            dxil_bytecode,
            fsr_dxil_bytecode,
            ui_dxil_bytecode,
            vfx_dxil_bytecodes,
            msdf_atlas_w,
            msdf_atlas_h,
            msdf_atlas_rgba,
            msdf_atlas,
            pipeline: None,
            mesh_id_to_slot: std::collections::BTreeMap::new(),
            mesh_id_meta: std::collections::BTreeMap::new(),
            tex_uploaded_count: 0,
            ui_tex_uploaded_count: 0,
            instances_scratch: Vec::with_capacity(256),
            lights_scratch: Vec::with_capacity(32),
            materials_scratch: Vec::with_capacity(32),
            ui_quads_scratch: Vec::with_capacity(256),
            ui_glyphs_scratch: Vec::with_capacity(1024),
            ui_quads_bytes_scratch: Vec::with_capacity(256 * 64),
            ui_glyphs_bytes_scratch: Vec::with_capacity(1024 * 48),
            dirty_ids_scratch: Vec::with_capacity(16),
            gpu_vfx_cmds_scratch: Vec::new(),
            prev_view_proj: None,
            prev_time_seconds: None,
            direct_instances_scratch: Vec::with_capacity(256),
            built_generation: 0,
            built_extent: (0, 0),
        }
    }

    /// Returns the most recent non-blocking DirectX 12 GPU pass timestamp breakdown (`PROF-002`, `TOOL-005`).
    #[must_use]
    pub fn last_gpu_timings(&self) -> monorok_core::GpuFrameTimings {
        self.pipeline.as_ref().map_or_else(
            monorok_core::GpuFrameTimings::default,
            monorok_rhi_dx12::Dx12Renderer::last_gpu_timings,
        )
    }

    /// Recompiles `shaders/dx12_rt.slang` and `shaders/dx12_ui_composite.slang` to SM 6.6
    /// `DXIL` and resets the cached DXR pipeline for live `.slang` shader hot-reloading (`SHD-003`).
    pub fn reload_shaders(&mut self, dx12_gpu: &monorok_rhi_dx12::Dx12Device) -> bool {
        let fresh = Self::initialize(dx12_gpu);
        if fresh.dxil_bytecode.is_none() {
            return false;
        }
        self.dxil_bytecode = fresh.dxil_bytecode;
        self.fsr_dxil_bytecode = fresh.fsr_dxil_bytecode;
        self.ui_dxil_bytecode = fresh.ui_dxil_bytecode;
        self.vfx_dxil_bytecodes = fresh.vfx_dxil_bytecodes;
        self.pipeline = None;
        true
    }

    /// Renders a hardware ray-traced DirectX 12 Ultimate (`DXR 1.1`) renderer frame (`GPU-002`).
    ///
    /// # Errors
    /// Returns [`monorok_rhi::RhiError`] if `DXR 1.1` / `DXIL` compilation is unavailable or GPU execution fails.
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub fn render_frame(
        &mut self,
        dx12_gpu: &mut monorok_rhi_dx12::Dx12Device,
        world: &monorok_ecs::World,
        store: &monorok_scene::EngineAssetStore,
        env: &monorok_scene::SceneEnvironment,
        width: u32,
        height: u32,
        frame_index: u32,
        time_seconds: f32,
        interpolation_alpha: f32,
        present_to_swapchain: bool,
        readback_rgba: bool,
    ) -> Result<Option<Vec<u8>>, monorok_rhi::RhiError> {
        self.render_frame_internal(
            dx12_gpu,
            world,
            Dx12StoreRef::Shared(store),
            env,
            None,
            width,
            height,
            frame_index,
            time_seconds,
            interpolation_alpha,
            present_to_swapchain,
            readback_rgba,
        )
    }

    /// Full windowed DirectX 12 Ultimate renderer frame entry point with GPU `UiTree`, `SpriteBatcher`,
    /// `Canvas2D`, 3-channel MSDF vector text, `OverlayLayerDesc`, and zero-copy swapchain present (`GPU-002`).
    #[inline(never)]
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub fn render_windowed_frame(
        &mut self,
        dx12_gpu: &mut monorok_rhi_dx12::Dx12Device,
        store: &mut monorok_scene::EngineAssetStore,
        world: &monorok_ecs::World,
        env: &monorok_scene::SceneEnvironment,
        ui_tree: Option<&mut monorok_ui::UiTree>,
        sprite_batcher: Option<&mut monorok_2d::SpriteBatcher>,
        canvas_2d: Option<&mut monorok_2d::Canvas2D>,
        interpolation_alpha: f32,
        width: u32,
        height: u32,
        frame_index: u32,
        time_seconds: f32,
        present_to_swapchain: bool,
        readback_rgba: bool,
    ) -> FrameOutcome {
        let dx12_ui_cap = self
            .pipeline
            .as_ref()
            .map_or(16, monorok_rhi_dx12::Dx12Renderer::ui_tile_capacity);
        let dx12_pbr_cap = self
            .pipeline
            .as_ref()
            .map_or(256, monorok_rhi_dx12::Dx12Renderer::pbr_tile_capacity);
        let (ui_quad_count, ui_glyph_count) = crate::frame_prep::encode_frame_ui_batches(
            width,
            height,
            &self.msdf_atlas,
            canvas_2d,
            sprite_batcher,
            ui_tree,
            |tex_id: u32| -> f32 {
                if tex_id == u32::MAX {
                    0.0
                } else if (tex_id & monorok_scene::EngineAssetStore::UI_TEXTURE_ID_FLAG) != 0 {
                    let ui_slot = tex_id & !monorok_scene::EngineAssetStore::UI_TEXTURE_ID_FLAG;
                    if ui_slot < dx12_ui_cap {
                        (16_384 + ui_slot) as f32
                    } else {
                        0.0
                    }
                } else {
                    let tile = 7u32.saturating_add(tex_id);
                    if tile < dx12_pbr_cap {
                        tile as f32
                    } else {
                        0.0
                    }
                }
            },
            &mut self.ui_quads_scratch,
            &mut self.ui_glyphs_scratch,
            &mut self.ui_quads_bytes_scratch,
            &mut self.ui_glyphs_bytes_scratch,
        );

        let (ov_w, ov_h, ov_dst, ov_lb, ov_bytes): (u32, u32, [u32; 4], bool, Vec<u8>) =
            if let Some(ov) = store.overlay_rgba8() {
                (
                    ov.width,
                    ov.height,
                    ov.dst_rect,
                    ov.letterbox_bars,
                    ov.rgba8.clone(),
                )
            } else {
                (0, 0, [0; 4], false, Vec::new())
            };

        let q_bytes = std::mem::take(&mut self.ui_quads_bytes_scratch);
        let g_bytes = std::mem::take(&mut self.ui_glyphs_bytes_scratch);
        let detached_ui = monorok_rhi_dx12::Dx12UiCompositeDesc {
            ui_quad_count,
            ui_quads_bytes: &q_bytes,
            ui_glyph_count,
            ui_glyphs_bytes: &g_bytes,
            overlay_width: ov_w,
            overlay_height: ov_h,
            overlay_dst_rect: ov_dst,
            overlay_letterbox: ov_lb,
            overlay_rgba8: &ov_bytes,
        };

        let res = self.render_frame_internal(
            dx12_gpu,
            world,
            Dx12StoreRef::Mut(store),
            env,
            Some(&detached_ui),
            width,
            height,
            frame_index,
            time_seconds,
            interpolation_alpha,
            present_to_swapchain,
            readback_rgba,
        );
        self.ui_quads_bytes_scratch = q_bytes;
        self.ui_glyphs_bytes_scratch = g_bytes;

        match res {
            Ok(Some(pixels)) => FrameOutcome::ReadbackRgba(pixels),
            Ok(None) => FrameOutcome::PresentedZeroCopy,
            Err(_) => FrameOutcome::Unavailable,
        }
    }

    fn try_append_dx12_topology(&mut self, store: &monorok_scene::EngineAssetStore) -> bool {
        let can_append = self.mesh_id_meta.iter().all(|(&id, &(vc, ic))| {
            store
                .meshes()
                .get(&id)
                .is_some_and(|m| m.positions.len() == vc && m.indices.len() == ic)
        });
        if !can_append {
            return false;
        }
        let Some(ref mut pipe) = self.pipeline else {
            return false;
        };
        let mut new_ids = Vec::new();
        let mut new_meshes = Vec::new();
        for (&mesh_id, m) in store.meshes() {
            if !self.mesh_id_to_slot.contains_key(&mesh_id) {
                new_ids.push((mesh_id, (m.positions.len(), m.indices.len())));
                new_meshes.push(monorok_rhi_dx12::GpuRtMeshAsset {
                    positions: m.positions.clone(),
                    normals: m.normals.clone(),
                    uvs: m.uvs.clone(),
                    indices: m.indices.clone(),
                });
            }
        }
        let base_slot = pipe.mesh_count() as u32;
        if !new_meshes.is_empty() && pipe.append_meshes(&new_meshes).is_err() {
            return false;
        }
        for (idx, (mesh_id, meta)) in new_ids.into_iter().enumerate() {
            self.mesh_id_to_slot.insert(mesh_id, base_slot + idx as u32);
            self.mesh_id_meta.insert(mesh_id, meta);
        }
        self.built_generation = store.topology_generation();
        true
    }

    fn rebuild_dx12_pipeline(
        &mut self,
        dx12_gpu: &mut monorok_rhi_dx12::Dx12Device,
        store: &monorok_scene::EngineAssetStore,
        width: u32,
        height: u32,
    ) -> Result<(), monorok_rhi::RhiError> {
        let Some(dxil) = self.dxil_bytecode.as_deref() else {
            return Err(monorok_rhi::RhiError::BackendInitFailed);
        };
        let mut gpu_meshes = Vec::with_capacity(store.mesh_count());
        self.mesh_id_to_slot.clear();
        self.mesh_id_meta.clear();
        for (&mesh_id, m) in store.meshes() {
            let slot = gpu_meshes.len() as u32;
            self.mesh_id_to_slot.insert(mesh_id, slot);
            self.mesh_id_meta
                .insert(mesh_id, (m.positions.len(), m.indices.len()));
            gpu_meshes.push(monorok_rhi_dx12::GpuRtMeshAsset {
                positions: m.positions.clone(),
                normals: m.normals.clone(),
                uvs: m.uvs.clone(),
                indices: m.indices.clone(),
            });
        }
        let mut new_pipe = dx12_gpu.create_renderer_with_ui(
            dxil,
            self.ui_dxil_bytecode.as_deref(),
            self.msdf_atlas_w,
            self.msdf_atlas_h,
            &self.msdf_atlas_rgba,
            width,
            height,
            &gpu_meshes,
        )?;
        if let Some(ref fsr_dxil) = self.fsr_dxil_bytecode {
            let _ = new_pipe.enable_fsr_upscaler(fsr_dxil);
        }
        if let Some([ref v0, ref v1, ref v2]) = self.vfx_dxil_bytecodes {
            let _ = new_pipe.enable_gpu_vfx_pool(v0, v1, v2);
        }
        self.pipeline = Some(new_pipe);
        self.built_generation = store.topology_generation();
        self.built_extent = (width, height);
        self.tex_uploaded_count = 0;
        self.ui_tex_uploaded_count = 0;
        self.prev_view_proj = None;
        Ok(())
    }

    fn ensure_dx12_renderer_and_resize(
        &mut self,
        dx12_gpu: &mut monorok_rhi_dx12::Dx12Device,
        store: &monorok_scene::EngineAssetStore,
        width: u32,
        height: u32,
    ) -> Result<(), monorok_rhi::RhiError> {
        if self.dxil_bytecode.is_none() {
            return Err(monorok_rhi::RhiError::BackendInitFailed);
        }
        if self.built_extent != (width, height) {
            if let Some(ref mut pipe) = self.pipeline {
                if pipe.resize_attachments(width, height).is_ok() {
                    self.built_extent = (width, height);
                    self.prev_view_proj = None;
                } else {
                    self.pipeline = None;
                }
            }
        }
        let topology_changed = self.built_generation != store.topology_generation();
        let mut need_full_rebuild = self.pipeline.is_none();
        if !need_full_rebuild && topology_changed && !self.try_append_dx12_topology(store) {
            need_full_rebuild = true;
        }
        if need_full_rebuild {
            self.rebuild_dx12_pipeline(dx12_gpu, store, width, height)?;
        }
        Ok(())
    }

    fn stream_dx12_atlas_tiles(&mut self, store: &monorok_scene::EngineAssetStore) {
        let Some(ref mut pipe) = self.pipeline else {
            return;
        };
        pipe.set_render_scale(store.render_scale(), store.fsr_sharpness());
        let pbr_cap = pipe.pbr_tile_capacity() as usize;
        let ui_cap = pipe.ui_tile_capacity() as usize;
        let upload_budget = store.streaming_upload_budget_bytes();
        let mut bytes_streamed = 0usize;

        if store.textures().len() < self.tex_uploaded_count {
            self.tex_uploaded_count = 0;
        }
        let mut next_tex_count = self.tex_uploaded_count;
        for (tex_idx, tex) in store
            .textures()
            .iter()
            .enumerate()
            .skip(self.tex_uploaded_count)
        {
            let tile_idx = 7 + tex_idx;
            if tile_idx >= pbr_cap {
                next_tex_count = store.textures().len();
                break;
            }
            if bytes_streamed > 0 && bytes_streamed >= upload_budget {
                break;
            }
            let _ = pipe.upload_pbr_atlas_tile(tile_idx as u32, tex.width, tex.height, &tex.rgba8);
            bytes_streamed = bytes_streamed.saturating_add(tex.rgba8.len());
            next_tex_count = tex_idx + 1;
        }
        self.tex_uploaded_count = next_tex_count;

        if store.ui_texture_count() < self.ui_tex_uploaded_count {
            self.ui_tex_uploaded_count = 0;
        }
        let mut next_ui_count = self.ui_tex_uploaded_count;
        for (slot, tex) in store
            .ui_textures()
            .iter()
            .enumerate()
            .take(ui_cap)
            .skip(self.ui_tex_uploaded_count)
        {
            if bytes_streamed > 0 && bytes_streamed >= upload_budget {
                break;
            }
            let _ = pipe.upload_ui_atlas_tile(slot as u32, tex.width, tex.height, &tex.rgba8);
            bytes_streamed = bytes_streamed.saturating_add(tex.rgba8.len());
            next_ui_count = slot + 1;
        }
        self.ui_tex_uploaded_count = next_ui_count;
    }

    fn sync_dx12_dirty_scene_mutations(&mut self, store_mut: &mut monorok_scene::EngineAssetStore) {
        let Some(ref mut pipe) = self.pipeline else {
            return;
        };
        let pbr_cap = pipe.pbr_tile_capacity() as usize;
        let ui_cap = pipe.ui_tile_capacity() as usize;
        if pipe.has_gpu_vfx_pool() {
            store_mut.set_gpu_vfx_engaged(true);
            let (dt_vfx, _, _) =
                store_mut.drain_gpu_vfx_emitter_cmds_into(&mut self.gpu_vfx_cmds_scratch);
            if !self.gpu_vfx_cmds_scratch.is_empty() || dt_vfx > 0.0 {
                pipe.queue_gpu_vfx_emitters(&self.gpu_vfx_cmds_scratch, dt_vfx);
            }
        }
        store_mut.drain_dirty_textures_into(&mut self.dirty_ids_scratch);
        for &dirty_tex in &self.dirty_ids_scratch {
            let tile_idx = 7 + (dirty_tex as usize);
            if tile_idx < pbr_cap {
                if let Some(tex) = store_mut.textures().get(dirty_tex as usize) {
                    let _ = pipe.upload_pbr_atlas_tile(
                        tile_idx as u32,
                        tex.width,
                        tex.height,
                        &tex.rgba8,
                    );
                }
            }
        }
        store_mut.drain_dirty_ui_textures_into(&mut self.dirty_ids_scratch);
        for &dirty_ui in &self.dirty_ids_scratch {
            if (dirty_ui as usize) < ui_cap {
                if let Some(tex) = store_mut.ui_textures().get(dirty_ui as usize) {
                    let _ = pipe.upload_ui_atlas_tile(dirty_ui, tex.width, tex.height, &tex.rgba8);
                }
            }
        }
        store_mut.drain_dirty_deformable_meshes_into(&mut self.dirty_ids_scratch);
        for &dirty_id in &self.dirty_ids_scratch {
            if let (Some(&slot), Some(m)) = (
                self.mesh_id_to_slot.get(&dirty_id),
                store_mut.meshes().get(&dirty_id),
            ) {
                let prev_pos = store_mut
                    .prev_deformable_positions(dirty_id)
                    .unwrap_or(&m.positions);
                let _ =
                    pipe.update_deformable_mesh(slot as usize, &m.positions, prev_pos, &m.normals);
            }
        }
        let _ = store_mut.take_materials_dirty();
    }

    fn pack_dx12_materials(&mut self, store: &monorok_scene::EngineAssetStore) {
        let pbr_tile_cap = self
            .pipeline
            .as_ref()
            .map_or(256, monorok_rhi_dx12::Dx12Renderer::pbr_tile_capacity);
        let resolve_dx12_mat_tex = |id: u32| -> Option<u32> {
            let clean = id
                & !(monorok_scene::EngineAssetStore::UI_TEXTURE_ID_FLAG
                    | monorok_scene::EngineAssetStore::HIRES_3D_TEXTURE_ID_FLAG);
            let tile = 7u32.saturating_add(clean);
            (tile < pbr_tile_cap).then_some(tile)
        };
        self.materials_scratch.clear();
        for mat in store.materials() {
            let albedo_tile = mat
                .albedo_texture
                .and_then(resolve_dx12_mat_tex)
                .unwrap_or(0);
            let normal_tile = mat
                .normal_texture
                .and_then(resolve_dx12_mat_tex)
                .unwrap_or(1);
            let mr_tile = mat
                .metallic_roughness_texture
                .and_then(resolve_dx12_mat_tex)
                .unwrap_or(2);
            let mask_plus_1 = mat
                .splat_mask_texture
                .and_then(resolve_dx12_mat_tex)
                .map_or(0.0, |t| (t + 1) as f32);
            self.materials_scratch.push(monorok_rhi_dx12::GpuMaterial {
                base_color: mat.base_color,
                emissive_metallic: [
                    mat.emissive[0],
                    mat.emissive[1],
                    mat.emissive[2],
                    mat.metallic,
                ],
                rough_uv_cutoff_coat: [
                    mat.roughness,
                    mat.uv_scale,
                    mat.alpha_cutoff,
                    mat.clearcoat,
                ],
                coat_rough_sheen_subsurf: [
                    mat.clearcoat_roughness,
                    mat.sheen_roughness,
                    mat.sheen_intensity,
                    mat.subsurface,
                ],
                tiles: [albedo_tile, normal_tile, mr_tile, 0],
                splat_detail_tiles: [
                    mat.splat_detail_textures[0]
                        .and_then(resolve_dx12_mat_tex)
                        .unwrap_or(0),
                    mat.splat_detail_textures[1]
                        .and_then(resolve_dx12_mat_tex)
                        .unwrap_or(0),
                    mat.splat_detail_textures[2]
                        .and_then(resolve_dx12_mat_tex)
                        .unwrap_or(0),
                    mat.splat_detail_textures[3]
                        .and_then(resolve_dx12_mat_tex)
                        .unwrap_or(0),
                ],
                splat_params: [
                    mask_plus_1,
                    mat.splat_detail_scale.max(0.05),
                    mat.splat_uv_per_metre.max(0.0),
                    0.0,
                ],
            });
        }
    }

    fn extract_dx12_instances(
        &mut self,
        store: &monorok_scene::EngineAssetStore,
        world: &monorok_ecs::World,
        env: &monorok_scene::SceneEnvironment,
        safe_fwd: monorok_math::Vec3,
        interpolation_alpha: f32,
        time_seconds: f32,
    ) {
        let alpha = interpolation_alpha.clamp(0.0, 1.0);
        let max_mat = (self.materials_scratch.len().saturating_sub(1)) as u32;
        self.instances_scratch.clear();
        let wind_shears = world.custom_column::<monorok_ecs::WindShear>();
        for (e, r) in world.renderables.iter() {
            if !r.visible || r.culled {
                continue;
            }
            let Some(&curr_tr) = world.transforms.get(e) else {
                continue;
            };
            let prev_tr = world.previous_transforms.get(e).map_or(curr_tr, |pt| pt.0);
            let interp = if alpha >= 0.999_9 {
                curr_tr
            } else {
                prev_tr.interpolate(&curr_tr, alpha)
            };
            let (local_c, local_r) = store.mesh_bounding_sphere(r.meshlet_asset_id);
            let sph = transform_local_sphere(&interp, local_c, local_r);
            let world_r = sph[3];
            let rel = monorok_math::Vec3::new(sph[0], sph[1], sph[2]) - env.camera_eye;
            let cam_dist = rel.length();
            if (!r.cast_shadows || cam_dist > 160.0 + world_r) && rel.dot(safe_fwd) + world_r < 0.04
            {
                continue;
            }
            let resolved_id =
                store.resolve_mesh_lod(r.meshlet_asset_id, (cam_dist - world_r).max(0.0));
            let m = interp.to_matrix();
            let pm = prev_tr.to_matrix();
            let mut transform_3x4 = [
                [m.cols[0][0], m.cols[1][0], m.cols[2][0], m.cols[3][0]],
                [m.cols[0][1], m.cols[1][1], m.cols[2][1], m.cols[3][1]],
                [m.cols[0][2], m.cols[1][2], m.cols[2][2], m.cols[3][2]],
            ];
            let mut prev_transform_3x4 = [
                [pm.cols[0][0], pm.cols[1][0], pm.cols[2][0], pm.cols[3][0]],
                [pm.cols[0][1], pm.cols[1][1], pm.cols[2][1], pm.cols[3][1]],
                [pm.cols[0][2], pm.cols[1][2], pm.cols[2][2], pm.cols[3][2]],
            ];
            if let Some(&ws) = wind_shears.and_then(|col| col.get(e)) {
                transform_3x4 = ws.apply_to_3x4(transform_3x4, ws.shear_xz);
                prev_transform_3x4 = ws.apply_to_3x4(prev_transform_3x4, ws.prev_shear_xz);
            }
            let slot = self
                .mesh_id_to_slot
                .get(&resolved_id)
                .or_else(|| self.mesh_id_to_slot.get(&r.meshlet_asset_id))
                .copied()
                .unwrap_or(0);
            self.instances_scratch
                .push(monorok_rhi_dx12::GpuRtMeshInstance {
                    mesh_index: slot,
                    material_index: r.material_slot.min(max_mat),
                    custom_id: e.index.saturating_add(1),
                    cast_shadows: r.cast_shadows,
                    force_opaque: true,
                    transform_3x4,
                    prev_transform_3x4,
                });
        }

        let prev_time = self.prev_time_seconds.unwrap_or(time_seconds);
        self.prev_time_seconds = Some(time_seconds);
        store.emit_terrain_and_foliage_instances(
            env.camera_eye,
            safe_fwd,
            time_seconds,
            prev_time,
            8_192usize.saturating_sub(self.instances_scratch.len()),
            &mut self.direct_instances_scratch,
        );
        for d in &self.direct_instances_scratch {
            if let Some(&mesh_slot) = self.mesh_id_to_slot.get(&d.mesh_asset_id) {
                let mat_idx = d.material_slot.min(max_mat);
                self.instances_scratch.push(monorok_rhi::GpuRtMeshInstance {
                    mesh_index: mesh_slot,
                    material_index: mat_idx,
                    custom_id: d.custom_id,
                    cast_shadows: d.cast_shadows,
                    force_opaque: true,
                    transform_3x4: d.transform_3x4,
                    prev_transform_3x4: d.prev_transform_3x4,
                });
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn pack_dx12_uniforms_and_lights(
        &mut self,
        world: &monorok_ecs::World,
        env: &monorok_scene::SceneEnvironment,
        basis: &crate::frame_prep::PreparedCameraBasis,
        width: u32,
        height: u32,
        frame_index: u32,
        time_seconds: f32,
    ) -> monorok_rhi_dx12::GpuFrameUniforms {
        let fov_y = basis.fov_y_rad.clamp(0.25, 2.2);
        crate::frame_prep::extract_world_punctual_lights_into(
            world,
            120.0,
            &mut self.lights_scratch,
        );
        let curr_vp =
            monorok_math::Mat4::perspective_infinite_reverse_z_rh(fov_y, basis.aspect, 0.1)
                * monorok_math::Mat4::look_at_rh(
                    env.camera_eye,
                    env.camera_eye + basis.forward,
                    monorok_math::Vec3::Y,
                );
        let prev_vp = self.prev_view_proj.unwrap_or(curr_vp);
        self.prev_view_proj = Some(curr_vp);
        let packed_counts =
            (self.lights_scratch.len().min(1023) as u32) | ((frame_index & 0xFFFF) << 16);
        let dx12_basis = crate::frame_prep::PreparedCameraBasis {
            fov_y_rad: fov_y,
            tan_half_fov_y: (fov_y * 0.5).tan(),
            ..*basis
        };
        crate::frame_prep::pack_frame_uniforms(
            env,
            &dx12_basis,
            &curr_vp,
            &prev_vp,
            time_seconds,
            0.0,
            env.wind_velocity,
            [width, height, packed_counts, 0],
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn render_frame_internal(
        &mut self,
        dx12_gpu: &mut monorok_rhi_dx12::Dx12Device,
        world: &monorok_ecs::World,
        mut store_arg: Dx12StoreRef<'_>,
        env: &monorok_scene::SceneEnvironment,
        ui_desc: Option<&monorok_rhi_dx12::Dx12UiCompositeDesc<'_>>,
        width: u32,
        height: u32,
        frame_index: u32,
        time_seconds: f32,
        interpolation_alpha: f32,
        present_to_swapchain: bool,
        readback_rgba: bool,
    ) -> Result<Option<Vec<u8>>, monorok_rhi::RhiError> {
        self.ensure_dx12_renderer_and_resize(dx12_gpu, store_arg.as_ref(), width, height)?;
        self.stream_dx12_atlas_tiles(store_arg.as_ref());
        if let Dx12StoreRef::Mut(ref mut store_mut) = store_arg {
            self.sync_dx12_dirty_scene_mutations(store_mut);
        }

        let store = store_arg.as_ref();
        self.pack_dx12_materials(store);
        let basis = crate::frame_prep::PreparedCameraBasis::from_env(env, width, height);
        self.extract_dx12_instances(
            store,
            world,
            env,
            basis.forward,
            interpolation_alpha,
            time_seconds,
        );
        let uni = self.pack_dx12_uniforms_and_lights(
            world,
            env,
            &basis,
            width,
            height,
            frame_index,
            time_seconds,
        );

        self.pipeline
            .as_mut()
            .ok_or(monorok_rhi::RhiError::BackendInitFailed)?
            .render_frame_with_ui(
                &uni,
                &self.instances_scratch,
                &self.materials_scratch,
                &self.lights_scratch,
                ui_desc,
                present_to_swapchain,
                readback_rgba,
            )
    }
}
