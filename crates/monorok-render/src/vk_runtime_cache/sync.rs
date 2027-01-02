use super::helpers::encode_store_gpu_materials_into;
use super::WindowedPersistentGpuCache;

impl WindowedPersistentGpuCache {
    fn stream_ui_atlas_textures(
        &mut self,
        store: &mut monorok_scene::EngineAssetStore,
        ui_cap: usize,
        frame_stream_budget: usize,
        streamed_bytes_this_frame: &mut usize,
    ) {
        if store.ui_texture_count() < self.ui_tex_uploaded_count {
            self.ui_tex_uploaded_count = 0;
        }
        if store.ui_texture_count() > self.ui_tex_uploaded_count {
            let end = store.ui_texture_count().min(ui_cap);
            while self.ui_tex_uploaded_count < end {
                let slot = self.ui_tex_uploaded_count;
                let tex = &store.ui_textures()[slot];
                let est_bytes = tex.rgba8.len();
                if *streamed_bytes_this_frame > 0
                    && *streamed_bytes_this_frame + est_bytes > frame_stream_budget
                {
                    break;
                }
                if let Some(ref mut pipe) = self.pipeline {
                    let _ = pipe.queue_ui_atlas_tile_update(
                        slot as u32,
                        tex.width,
                        tex.height,
                        &tex.rgba8,
                    );
                }
                if let Some(ref mut mpipe) = self.modern_pipeline {
                    let _ = mpipe.queue_ui_atlas_tile_update(
                        slot as u32,
                        tex.width,
                        tex.height,
                        &tex.rgba8,
                    );
                }
                *streamed_bytes_this_frame += est_bytes;
                self.ui_tex_uploaded_count += 1;
            }
        }
        store.drain_dirty_ui_textures_into(&mut self.dirty_ids_scratch);
        for &dirty_ui_slot in &self.dirty_ids_scratch {
            if (dirty_ui_slot as usize) < ui_cap {
                if let Some(tex) = store.ui_textures().get(dirty_ui_slot as usize) {
                    if let Some(ref mut pipe) = self.pipeline {
                        let _ = pipe.queue_ui_atlas_tile_update(
                            dirty_ui_slot,
                            tex.width,
                            tex.height,
                            &tex.rgba8,
                        );
                    }
                    if let Some(ref mut mpipe) = self.modern_pipeline {
                        let _ = mpipe.queue_ui_atlas_tile_update(
                            dirty_ui_slot,
                            tex.width,
                            tex.height,
                            &tex.rgba8,
                        );
                    }
                }
            }
        }
    }

    fn stream_rt_bindless_hires_and_sky(
        &mut self,
        store: &mut monorok_scene::EngineAssetStore,
        hires_cap: u32,
        bindless_cap: u32,
        frame_stream_budget: usize,
        streamed_bytes_this_frame: &mut usize,
    ) {
        let Some(ref mut pipe) = self.pipeline else {
            return;
        };
        if store.compressed_texture_count() < self.compressed_tex_uploaded_count {
            self.compressed_tex_uploaded_count = 0;
        }
        if store.compressed_texture_count() > self.compressed_tex_uploaded_count {
            let end = store.compressed_texture_count().min(bindless_cap as usize);
            let start_slot = self.compressed_tex_uploaded_count as u32;
            let mut batch: Vec<&monorok_rhi_vk::CompressedTextureAsset> = Vec::new();
            while self.compressed_tex_uploaded_count < end {
                let tex = &store.compressed_textures()[self.compressed_tex_uploaded_count];
                let est_bytes = tex.total_bytes().max(64);
                if !batch.is_empty() && *streamed_bytes_this_frame + est_bytes > frame_stream_budget
                {
                    break;
                }
                batch.push(tex);
                *streamed_bytes_this_frame += est_bytes;
                self.compressed_tex_uploaded_count += 1;
            }
            if !batch.is_empty() {
                let _ = pipe.upload_bindless_textures_batch(start_slot, &batch);
            }
        }
        if store.hires_3d_texture_count() < self.hires_tex_uploaded_count {
            self.hires_tex_uploaded_count = 0;
        }
        if store.hires_3d_texture_count() > self.hires_tex_uploaded_count {
            let end = store.hires_3d_texture_count().min(hires_cap as usize);
            while self.hires_tex_uploaded_count < end {
                let slot = self.hires_tex_uploaded_count;
                let tex = &store.hires_3d_textures()[slot];
                let est_bytes = tex.rgba8.len();
                if *streamed_bytes_this_frame > 0
                    && *streamed_bytes_this_frame + est_bytes > frame_stream_budget
                {
                    break;
                }
                let _ = pipe.queue_hires_3d_layer_update(
                    slot as u32,
                    tex.width,
                    tex.height,
                    &tex.rgba8,
                );
                *streamed_bytes_this_frame += est_bytes;
                self.hires_tex_uploaded_count += 1;
            }
        }
        if store.sky_cubemap_strip(0).is_none() || store.sky_cubemap_strip(1).is_none() {
            pipe.clear_sky_cubemaps();
        } else {
            for slot_i in 0..2 {
                if store.take_sky_cubemap_dirty(slot_i) {
                    if let Some(st) = store.sky_cubemap_strip(slot_i) {
                        let _ =
                            pipe.update_sky_cubemap_strip(slot_i, st.width, st.height, &st.rgba8);
                    }
                }
            }
        }
        if store.sky_clouds_texture().is_none() {
            pipe.clear_sky_clouds();
        } else if store.take_sky_clouds_dirty() {
            if let Some(ct) = store.sky_clouds_texture() {
                let _ = pipe.update_sky_clouds_image(ct.width, ct.height, &ct.rgba8);
            }
        }
    }

    fn sync_dirty_textures_and_materials(
        &mut self,
        store: &mut monorok_scene::EngineAssetStore,
        hires_cap: u32,
        bindless_cap: u32,
    ) {
        store.drain_dirty_hires_3d_textures_into(&mut self.dirty_ids_scratch);
        if let Some(ref mut pipe) = self.pipeline {
            for &dirty_hr_slot in &self.dirty_ids_scratch {
                if dirty_hr_slot < hires_cap {
                    if let Some(tex) = store.hires_3d_textures().get(dirty_hr_slot as usize) {
                        let _ = pipe.queue_hires_3d_layer_update(
                            dirty_hr_slot,
                            tex.width,
                            tex.height,
                            &tex.rgba8,
                        );
                    }
                }
            }
        }

        store.drain_dirty_compressed_textures_into(&mut self.dirty_ids_scratch);
        if let Some(ref mut pipe) = self.pipeline {
            for &dirty_b_slot in &self.dirty_ids_scratch {
                if dirty_b_slot < bindless_cap {
                    if let Some(tex) = store.compressed_textures().get(dirty_b_slot as usize) {
                        let _ = pipe.update_bindless_texture(dirty_b_slot, tex);
                    }
                }
            }
        }

        store.drain_dirty_textures_into(&mut self.dirty_ids_scratch);
        for &dirty_tex in &self.dirty_ids_scratch {
            if let (Some(&tile_idx), Some(tex)) = (
                self.tex_slot_to_tile.get(dirty_tex as usize),
                store.textures().get(dirty_tex as usize),
            ) {
                if let Some(ref mut pipe) = self.pipeline {
                    let _ = pipe
                        .queue_pbr_atlas_tile_update(tile_idx, tex.width, tex.height, &tex.rgba8);
                }
                if let Some(ref mut mpipe) = self.modern_pipeline {
                    let _ = mpipe
                        .queue_pbr_atlas_tile_update(tile_idx, tex.width, tex.height, &tex.rgba8);
                }
            }
        }

        if store.take_materials_dirty() {
            encode_store_gpu_materials_into(
                store,
                &self.tex_slot_to_tile,
                hires_cap,
                bindless_cap,
                &mut self.materials_scratch,
            );
            if let Some(ref mut pipe) = self.pipeline {
                let _ = pipe.update_materials(&self.materials_scratch);
            }
            if let Some(ref mut mpipe) = self.modern_pipeline {
                mpipe.update_materials(&self.materials_scratch);
            }
        }
    }

    fn sync_xray_particle_dispatches(&mut self, store: &mut monorok_scene::EngineAssetStore) {
        store.drain_xray_particle_dispatches_into(&mut self.xray_dispatches_scratch);
        if self.xray_dispatches_scratch.is_empty() {
            return;
        }
        let Some(ref mut pipe) = self.pipeline else {
            self.xray_dispatches_scratch.clear();
            return;
        };
        let mesh_cull_meta = &self.mesh_cull_meta;
        for mut disp in self.xray_dispatches_scratch.drain(..) {
            disp.quad_spans.retain_mut(|sp| {
                if let Some(slot) = mesh_cull_meta.get_slot(sp.mesh_id_or_slot) {
                    sp.mesh_id_or_slot = slot;
                    true
                } else {
                    false
                }
            });
            disp.pool_clears.retain_mut(|clr| {
                if let Some(slot) = mesh_cull_meta.get_slot(clr.mesh_id_or_slot) {
                    clr.mesh_id_or_slot = slot;
                    true
                } else {
                    false
                }
            });
            pipe.queue_xray_particle_dispatch(disp);
        }
    }

    fn try_dispatch_gpu_skinning_for_mesh(
        &mut self,
        store: &monorok_scene::EngineAssetStore,
        dirty_id: u32,
        slot: usize,
        m: &monorok_scene::RuntimeMeshAsset,
    ) -> bool {
        if !store.gpu_compute_skinning_enabled() {
            return false;
        }
        let Some(stream) = store.gpu_skin_stream(dirty_id) else {
            return false;
        };
        if stream.curr_bones.is_empty() || stream.bind_positions.len() != m.positions.len() {
            return false;
        }
        let bind_verts = self.skin_bind_cache.entry(dirty_id).or_insert_with(|| {
            (0..stream.bind_positions.len())
                .map(|vi| monorok_rhi::GpuBindSkinVertex {
                    position: stream.bind_positions[vi],
                    u: stream.bind_uvs[vi][0],
                    normal: stream.bind_normals[vi],
                    v: stream.bind_uvs[vi][1],
                    bone_indices: stream.bone_indices[vi],
                    bone_weights: stream.bone_weights[vi],
                })
                .collect()
        });
        if let Some(ref mut pipe) = self.pipeline {
            if pipe.has_gpu_skinning()
                && pipe.register_mesh_skin_bind(slot, bind_verts).is_ok()
                && pipe
                    .queue_gpu_skin_dispatch(slot, &stream.curr_bones, &stream.prev_bones)
                    .is_ok()
            {
                self.gpu_skin_dispatches += 1;
                return true;
            }
        } else if let Some(ref mut mpipe) = self.modern_pipeline {
            if mpipe.has_gpu_skinning()
                && mpipe.register_mesh_skin_bind(slot, bind_verts).is_ok()
                && mpipe
                    .queue_gpu_skin_dispatch(slot, &stream.curr_bones)
                    .is_ok()
            {
                self.gpu_skin_dispatches += 1;
                return true;
            }
        }
        false
    }

    fn sync_dirty_deformable_meshes(&mut self, store: &mut monorok_scene::EngineAssetStore) {
        let mut dirty_ids = std::mem::take(&mut self.dirty_ids_scratch);
        store.drain_dirty_deformable_meshes_into(&mut dirty_ids);
        for &dirty_id in &dirty_ids {
            let needs_full_rebuild = store.take_deformable_full_rebuild(dirty_id);
            let Some(slot) = self.mesh_cull_meta.get_slot(dirty_id) else {
                continue;
            };
            self.mesh_cull_meta.refresh_from_store(dirty_id, store);
            let Some(m) = store.meshes().get(&dirty_id) else {
                continue;
            };
            if self.try_dispatch_gpu_skinning_for_mesh(store, dirty_id, slot as usize, m) {
                continue;
            }
            let prev_pos = store
                .prev_deformable_positions(dirty_id)
                .unwrap_or(&m.positions);
            if let Some(ref mut pipe) = self.pipeline {
                let _ = pipe.refit_deformable_blas_with_attributes_ex(
                    slot as usize,
                    &m.positions,
                    prev_pos,
                    &m.normals,
                    Some(&m.uvs),
                    store.deformable_vertex_colors(dirty_id),
                    needs_full_rebuild,
                );
            }
            if let Some(ref mut mpipe) = self.modern_pipeline {
                let _ = mpipe.update_deformable_mesh(slot as usize, &m.positions, &m.normals);
            }
        }
        self.dirty_ids_scratch = dirty_ids;
    }

    pub(super) fn sync_scene_meshes_and_materials(
        &mut self,
        store: &mut monorok_scene::EngineAssetStore,
        want_modern: bool,
    ) {
        let frame_stream_budget = store.streaming_upload_budget_bytes();
        let mut streamed_bytes_this_frame = 0usize;

        let ui_cap = self.active_ui_tile_capacity(want_modern);
        self.stream_ui_atlas_textures(
            store,
            ui_cap,
            frame_stream_budget,
            &mut streamed_bytes_this_frame,
        );

        let hires_cap = self
            .pipeline
            .as_ref()
            .map_or(0, monorok_rhi_vk::VulkanRenderer::hires_3d_layer_capacity);
        let bindless_cap = self.pipeline.as_ref().map_or(
            0,
            monorok_rhi_vk::VulkanRenderer::bindless_3d_texture_capacity,
        );
        self.stream_rt_bindless_hires_and_sky(
            store,
            hires_cap,
            bindless_cap,
            frame_stream_budget,
            &mut streamed_bytes_this_frame,
        );
        self.sync_dirty_textures_and_materials(store, hires_cap, bindless_cap);
        self.sync_xray_particle_dispatches(store);
        self.sync_dirty_deformable_meshes(store);
    }
}
