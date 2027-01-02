use std::collections::BTreeMap;

use super::helpers::{
    collect_cutout_mesh_ids_into, encode_store_gpu_materials_into, fill_gpu_mesh_scratch,
    upload_initial_rt_store_assets,
};
use super::WindowedPersistentGpuCache;

impl WindowedPersistentGpuCache {
    fn register_appended_mesh_slots(
        &mut self,
        base_slot: u32,
        store: &monorok_scene::EngineAssetStore,
    ) {
        for (idx, (mesh_id, meta)) in self.new_ids_scratch.drain(..).enumerate() {
            let slot = base_slot + idx as u32;
            self.mesh_id_to_slot.insert(mesh_id, slot);
            self.mesh_cull_meta.insert_from_store(mesh_id, slot, store);
            self.mesh_id_meta.insert(mesh_id, meta);
        }
    }

    fn existing_meshes_match_meta(&self, store: &monorok_scene::EngineAssetStore) -> bool {
        self.mesh_id_meta.iter().all(|(&id, &(vc, ic, def))| {
            store.meshes().get(&id).is_some_and(|m| {
                m.positions.len() == vc && m.indices.len() == ic && m.deformable == def
            })
        })
    }

    fn try_append_modern_topology(&mut self, store: &mut monorok_scene::EngineAssetStore) -> bool {
        let new_mesh_count = store.meshes().len().saturating_sub(self.mesh_id_meta.len());
        let can_append = self.modern_pipeline.as_ref().is_some_and(|mpipe| {
            new_mesh_count <= 64
                && store.textures().len() >= self.tex_slot_to_tile.len()
                && (7 + store.textures().len() as u32) <= mpipe.pbr_tile_capacity()
                && store.materials().len().max(1) <= mpipe.material_capacity()
                && self.existing_meshes_match_meta(store)
        });
        if !can_append {
            return false;
        }
        self.new_ids_scratch.clear();
        self.deform_flags_scratch.clear();
        let mut appended_len = 0usize;
        for (&mesh_id, m) in store.meshes() {
            if !self.mesh_id_to_slot.contains_key(&mesh_id) {
                self.new_ids_scratch
                    .push((mesh_id, (m.positions.len(), m.indices.len(), m.deformable)));
                fill_gpu_mesh_scratch(&mut self.gpu_meshes_scratch, appended_len, m);
                self.deform_flags_scratch.push(m.deformable);
                appended_len += 1;
            }
        }
        let base_slot = {
            let Some(ref mut mpipe) = self.modern_pipeline else {
                return false;
            };
            let old_tex_len = self.tex_slot_to_tile.len();
            for (tex_idx, tex) in store.textures().iter().enumerate().skip(old_tex_len) {
                let tile_idx = 7 + (tex_idx as u32);
                if mpipe
                    .queue_pbr_atlas_tile_update(tile_idx, tex.width, tex.height, &tex.rgba8)
                    .is_err()
                {
                    return false;
                }
                self.tex_slot_to_tile.push(tile_idx);
            }
            let base = mpipe.mesh_count() as u32;
            if appended_len > 0
                && mpipe
                    .append_meshes(
                        &self.gpu_meshes_scratch[..appended_len],
                        &self.deform_flags_scratch,
                    )
                    .is_err()
            {
                return false;
            }
            encode_store_gpu_materials_into(
                store,
                &self.tex_slot_to_tile,
                0,
                0,
                &mut self.materials_scratch,
            );
            mpipe.update_materials(&self.materials_scratch);
            base
        };
        self.register_appended_mesh_slots(base_slot, store);
        self.built_generation = store.topology_generation();
        let _ = store.take_materials_dirty();
        true
    }

    fn try_append_rt_topology(
        &mut self,
        store: &mut monorok_scene::EngineAssetStore,
        world: &monorok_ecs::World,
    ) -> bool {
        let new_mesh_count = store.meshes().len().saturating_sub(self.mesh_id_meta.len());
        let can_append = self.pipeline.as_ref().is_some_and(|pipe| {
            new_mesh_count <= 64
                && store.textures().len() >= self.tex_slot_to_tile.len()
                && (7 + store.textures().len() as u32) <= pipe.pbr_tile_capacity()
                && self.existing_meshes_match_meta(store)
        });
        if !can_append {
            return false;
        }
        collect_cutout_mesh_ids_into(store, world, &mut self.cutout_meshes_scratch);
        self.new_ids_scratch.clear();
        self.deform_flags_scratch.clear();
        self.opaque_flags_scratch.clear();
        let mut appended_len = 0usize;
        for (&mesh_id, m) in store.meshes() {
            if !self.mesh_id_to_slot.contains_key(&mesh_id) {
                self.new_ids_scratch
                    .push((mesh_id, (m.positions.len(), m.indices.len(), m.deformable)));
                fill_gpu_mesh_scratch(&mut self.gpu_meshes_scratch, appended_len, m);
                self.deform_flags_scratch.push(m.deformable);
                self.opaque_flags_scratch
                    .push(!self.cutout_meshes_scratch.contains(&mesh_id));
                appended_len += 1;
            }
        }
        let base_slot = {
            let Some(ref mut pipe) = self.pipeline else {
                return false;
            };
            let old_tex_len = self.tex_slot_to_tile.len();
            for (tex_idx, tex) in store.textures().iter().enumerate().skip(old_tex_len) {
                let tile_idx = 7 + (tex_idx as u32);
                if pipe
                    .queue_pbr_atlas_tile_update(tile_idx, tex.width, tex.height, &tex.rgba8)
                    .is_err()
                {
                    return false;
                }
                self.tex_slot_to_tile.push(tile_idx);
            }
            let base = pipe.mesh_count() as u32;
            if appended_len > 0
                && pipe
                    .append_meshes(
                        &self.gpu_meshes_scratch[..appended_len],
                        &self.deform_flags_scratch,
                        &self.opaque_flags_scratch,
                    )
                    .is_err()
            {
                return false;
            }
            let hires_cap = pipe.hires_3d_layer_capacity();
            let bindless_cap = pipe.bindless_3d_texture_capacity();
            encode_store_gpu_materials_into(
                store,
                &self.tex_slot_to_tile,
                hires_cap,
                bindless_cap,
                &mut self.materials_scratch,
            );
            if pipe.update_materials(&self.materials_scratch).is_err() {
                return false;
            }
            base
        };
        self.register_appended_mesh_slots(base_slot, store);
        self.built_generation = store.topology_generation();
        let _ = store.take_materials_dirty();
        true
    }

    #[allow(clippy::too_many_arguments)]
    fn build_modern_pipeline(
        &self,
        vk_gpu: &mut monorok_rhi_vk::Vulkan13Device,
        width: u32,
        height: u32,
        interactive: bool,
        pbr_w: u32,
        pbr_h: u32,
        packer: &monorok_rhi_vk::PbrAtlasPacker,
        gpu_meshes: &[monorok_rhi_vk::GpuRtMeshAsset],
        deform_flags: &[bool],
        gpu_mats: &[monorok_rhi_vk::GpuMaterial],
    ) -> Option<monorok_rhi_vk::VulkanModernRasterPipeline> {
        let (mc, md, mv, mh, ms, ui_bin_spv, ui_spv) = (
            self.modern_clear_spirv.as_deref()?,
            self.modern_depth_spirv.as_deref()?,
            self.modern_vis64_spirv.as_deref()?,
            self.modern_hiz_spirv.as_deref()?,
            self.modern_shade_spirv.as_deref()?,
            self.ui_bin_spirv.as_deref()?,
            self.ui_spirv.as_deref()?,
        );
        let (mod_w, mod_h, pbr_rgba8) = if interactive {
            (pbr_w, pbr_h, Vec::new())
        } else {
            packer.build_atlas_rgba8()
        };
        let mut mpipe = vk_gpu
            .create_modern_raster_pipeline(&monorok_rhi_vk::ModernRasterInitDesc {
                clear_spirv: mc,
                clear_entry: "csClearModernVisBuffers",
                depth_spirv: md,
                depth_entry: "csRasterDepthPrepass",
                vis64_spirv: mv,
                vis64_entry: "csRasterVis64Write",
                hiz_spirv: mh,
                hiz_entry: "csBuildModernHiZMip",
                shade_spirv: ms,
                shade_entry: "csShadeModernVis64PbrAndPost",
                ui_bin_spirv: ui_bin_spv,
                ui_bin_entry: "csBinUiTiles",
                ui_spirv: ui_spv,
                ui_entry: "csCompositeUiSpritesAndMsdf",
                width,
                height,
                meshes: gpu_meshes,
                deformable_flags: deform_flags,
                materials: gpu_mats,
                pbr_atlas_w: mod_w,
                pbr_atlas_h: mod_h,
                pbr_atlas_tile_px: packer.tile_px(),
                pbr_atlas_rgba8: &pbr_rgba8,
                msdf_atlas_w: self.msdf_atlas_w,
                msdf_atlas_h: self.msdf_atlas_h,
                msdf_atlas_rgba8: &self.msdf_atlas_rgba,
            })
            .ok()?;
        if interactive {
            let _ = mpipe.upload_pbr_tiles_batch(packer.tiles());
        }
        if let Some(ref tp) = self.modern_two_phase_spirvs {
            let _ = mpipe.enable_two_phase_indirect_culling(&tp[0], &tp[1], &tp[2], &tp[3], &tp[4]);
        }
        if let Some(ref msb) = self.modern_skin_batch_spirv {
            let _ = mpipe.enable_gpu_skinning(msb);
        }
        if let Some(ref fsr_spv) = self.fsr_spirv {
            let _ = mpipe.enable_fsr_upscaler(fsr_spv);
        }
        if let Some([ref v0, ref v1, ref v2]) = self.gpu_vfx_spirvs {
            let _ = mpipe.enable_gpu_vfx_pool(v0, v1, v2);
        }
        if self.decal_spirv.is_some() || self.froxel_spirvs.is_some() || self.vsm_spirvs.is_some() {
            let _ = mpipe.enable_vsm_decal_fog_stack(
                self.decal_spirv.as_deref(),
                self.froxel_spirvs.as_ref(),
                self.vsm_spirvs.as_ref(),
            );
        }
        Some(mpipe)
    }

    #[allow(clippy::too_many_arguments)]
    fn build_rt_pipeline(
        &self,
        vk_gpu: &mut monorok_rhi_vk::Vulkan13Device,
        store: &monorok_scene::EngineAssetStore,
        width: u32,
        height: u32,
        pbr_w: u32,
        pbr_h: u32,
        packer: &monorok_rhi_vk::PbrAtlasPacker,
        gpu_meshes: &[monorok_rhi_vk::GpuRtMeshAsset],
        deform_flags: &[bool],
        opaque_flags: &[bool],
        gpu_mats: &[monorok_rhi_vk::GpuMaterial],
    ) -> (Option<monorok_rhi_vk::VulkanRenderer>, usize) {
        let (
            Some(photon_spv),
            Some(rt_spv),
            Some(hb_spv),
            Some(hr_spv),
            Some(post_spv),
            Some(ui_bin_spv),
            Some(ui_spv),
        ) = (
            self.photon_spirv.as_deref(),
            self.rt_spirv.as_deref(),
            self.hist_build_spirv.as_deref(),
            self.hist_resolve_spirv.as_deref(),
            self.post_spirv.as_deref(),
            self.ui_bin_spirv.as_deref(),
            self.ui_spirv.as_deref(),
        )
        else {
            return (None, 0);
        };
        let Ok(mut pipe) = vk_gpu.create_renderer(&monorok_rhi_vk::RendererInitDesc {
            photon_spirv: photon_spv,
            photon_entry: "csEmitCausticPhotons",
            rt_spirv: rt_spv,
            rt_entry: "csPrimaryReStirGiVolumetrics",
            hist_build_spirv: hb_spv,
            hist_build_entry: "csBuildLuminanceHistogram",
            hist_resolve_spirv: hr_spv,
            hist_resolve_entry: "csResolveLuminanceHistogram",
            atrous_spirv: self.atrous_spirv.as_deref(),
            atrous_entry: "csSvgfAtrousWavelet",
            post_spirv: post_spv,
            post_entry: "csSvgfTemporalAndCinematicPost",
            ui_bin_spirv: ui_bin_spv,
            ui_bin_entry: "csBinUiTiles",
            ui_spirv: ui_spv,
            ui_entry: "csCompositeUiSpritesAndMsdf",
            width,
            height,
            meshes: gpu_meshes,
            deformable_flags: deform_flags,
            opaque_flags,
            materials: gpu_mats,
            pbr_atlas_w: pbr_w,
            pbr_atlas_h: pbr_h,
            pbr_atlas_tile_px: packer.tile_px(),
            pbr_atlas_rgba8: &[],
            msdf_atlas_w: self.msdf_atlas_w,
            msdf_atlas_h: self.msdf_atlas_h,
            msdf_atlas_rgba8: &self.msdf_atlas_rgba,
        }) else {
            return (None, 0);
        };
        let _ = pipe.upload_pbr_tiles_batch(packer.tiles());
        if let Some(ref cl_spv) = self.cluster_light_spirv {
            let _ = pipe.enable_clustered_light_grid(cl_spv);
        }
        if let Some(ref sb_spv) = self.skin_batch_spirv {
            let _ = pipe.enable_gpu_skinning(sb_spv);
        }
        if let Some(ref fsr_spv) = self.fsr_spirv {
            let _ = pipe.enable_fsr_upscaler(fsr_spv);
        }
        if let Some([ref v0, ref v1, ref v2]) = self.gpu_vfx_spirvs {
            let _ = pipe.enable_gpu_vfx_pool(v0, v1, v2);
        }
        if let Some(ref xspv) = self.xray_particle_spirvs {
            let refs = [
                xspv[0].as_slice(),
                xspv[1].as_slice(),
                xspv[2].as_slice(),
                xspv[3].as_slice(),
                xspv[4].as_slice(),
                xspv[5].as_slice(),
                xspv[6].as_slice(),
            ];
            let _ = pipe.enable_xray_gpu_particles(&refs);
        }
        if let Some(ref sky_spv) = self.sky_lut_spirv {
            let _ = pipe.enable_sky_lut(sky_spv);
        }
        if let Some(ref tr_spv) = self.temporal_reproject_spirv {
            let _ = pipe.enable_temporal_reproject(tr_spv);
        }
        if let (Some(ref inject_spv), Some([_, ref march_spv, _])) =
            (&self.rt_froxel_inject_spirv, &self.froxel_spirvs)
        {
            let _ = pipe.enable_rt_froxel_fog(inject_spv, march_spv);
        }
        if let (Some(ref down_spv), Some(ref up_spv)) =
            (&self.bloom_down_spirv, &self.bloom_up_spirv)
        {
            let _ = pipe.enable_dual_kawase_bloom(down_spv, up_spv);
        }
        if let Some(ref wind_spv) = self.foliage_wind_spirv {
            let _ = pipe.enable_foliage_wind(wind_spv);
        }
        let initial_ui_uploaded = upload_initial_rt_store_assets(&mut pipe, store);
        (Some(pipe), initial_ui_uploaded)
    }

    #[allow(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        clippy::fn_params_excessive_bools
    )]
    fn rebuild_vulkan_pipeline(
        &mut self,
        vk_gpu: &mut monorok_rhi_vk::Vulkan13Device,
        store: &mut monorok_scene::EngineAssetStore,
        world: &monorok_ecs::World,
        want_modern: bool,
        width: u32,
        height: u32,
        present_to_swapchain: bool,
        extent_changed: bool,
        mode_changed: bool,
    ) {
        self.pipeline = None;
        self.modern_pipeline = None;

        let interactive = present_to_swapchain || width >= 640;
        let (pbr_w, pbr_h, tile_px) = if interactive {
            (8_192u32, 8_192u32, 256u32)
        } else {
            let total_est = (store.textures().len() as u32).saturating_add(8);
            let mut g = 2u32;
            while g.saturating_mul(g) < total_est {
                g = g.saturating_mul(2);
            }
            (g * 64, g * 64, 64)
        };
        let mut packer = monorok_rhi_vk::PbrAtlasPacker::with_tile_size(tile_px);
        let mut tex_slot_to_tile = Vec::with_capacity(store.textures().len());
        for tex in store.textures() {
            tex_slot_to_tile.push(packer.add_rgba8_texture(tex.width, tex.height, &tex.rgba8));
        }

        self.skin_bind_cache.clear();

        collect_cutout_mesh_ids_into(store, world, &mut self.cutout_meshes_scratch);
        self.deform_flags_scratch.clear();
        self.opaque_flags_scratch.clear();
        let mut mesh_count = 0usize;
        let mut id_map = BTreeMap::new();
        let mut meta_map = BTreeMap::new();
        for (&mesh_id, m) in store.meshes() {
            let slot = mesh_count as u32;
            id_map.insert(mesh_id, slot);
            meta_map.insert(mesh_id, (m.positions.len(), m.indices.len(), m.deformable));
            fill_gpu_mesh_scratch(&mut self.gpu_meshes_scratch, mesh_count, m);
            self.deform_flags_scratch.push(m.deformable);
            self.opaque_flags_scratch
                .push(!self.cutout_meshes_scratch.contains(&mesh_id));
            mesh_count += 1;
        }

        let est_hires_cap = if want_modern {
            0
        } else if interactive {
            monorok_rhi_vk::HIRES_3D_INTERACTIVE_LAYERS
        } else {
            2
        };
        let est_bindless_cap = if want_modern {
            0
        } else {
            monorok_rhi_vk::MAX_BINDLESS_3D_TEXTURES
        };
        encode_store_gpu_materials_into(
            store,
            &tex_slot_to_tile,
            est_hires_cap,
            est_bindless_cap,
            &mut self.materials_scratch,
        );

        let gpu_meshes_buf = std::mem::take(&mut self.gpu_meshes_scratch);
        let deform_buf = std::mem::take(&mut self.deform_flags_scratch);
        let opaque_buf = std::mem::take(&mut self.opaque_flags_scratch);
        let mats_buf = std::mem::take(&mut self.materials_scratch);

        if want_modern {
            self.modern_pipeline = self.build_modern_pipeline(
                vk_gpu,
                width,
                height,
                interactive,
                pbr_w,
                pbr_h,
                &packer,
                &gpu_meshes_buf[..mesh_count],
                &deform_buf,
                &mats_buf,
            );
        } else {
            let (created, initial_ui_uploaded) = self.build_rt_pipeline(
                vk_gpu,
                store,
                width,
                height,
                pbr_w,
                pbr_h,
                &packer,
                &gpu_meshes_buf[..mesh_count],
                &deform_buf,
                &opaque_buf,
                &mats_buf,
            );
            self.ui_tex_uploaded_count = initial_ui_uploaded;
            self.pipeline = created;
        }

        self.gpu_meshes_scratch = gpu_meshes_buf;
        self.deform_flags_scratch = deform_buf;
        self.opaque_flags_scratch = opaque_buf;
        self.materials_scratch = mats_buf;

        self.mesh_cull_meta.clear();
        for (&mesh_id, &slot) in &id_map {
            self.mesh_cull_meta.insert_from_store(mesh_id, slot, store);
        }
        self.mesh_id_to_slot = id_map;
        self.mesh_id_meta = meta_map;
        self.tex_slot_to_tile = tex_slot_to_tile;
        if want_modern || self.pipeline.is_none() {
            self.ui_tex_uploaded_count = 0;
        } else {
            store.drain_dirty_ui_textures_into(&mut self.dirty_ids_scratch);
        }
        self.hires_tex_uploaded_count = store.hires_3d_texture_count();
        self.compressed_tex_uploaded_count = store
            .compressed_texture_count()
            .min(monorok_rhi_vk::MAX_BINDLESS_3D_TEXTURES as usize);
        for s_i in 0..2 {
            let _ = store.take_sky_cubemap_dirty(s_i);
        }
        let _ = store.take_sky_clouds_dirty();
        self.built_generation = store.topology_generation();
        self.built_extent = (width, height);
        self.built_modern_mode = want_modern;
        if extent_changed || mode_changed {
            self.prev_view_proj = None;
        }
        store.drain_dirty_deformable_meshes_into(&mut self.dirty_ids_scratch);
        store.drain_dirty_textures_into(&mut self.dirty_ids_scratch);
        store.drain_dirty_compressed_textures_into(&mut self.dirty_ids_scratch);
        let _ = store.take_materials_dirty();
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn ensure_vulkan_renderer_and_resize(
        &mut self,
        vk_gpu: &mut monorok_rhi_vk::Vulkan13Device,
        store: &mut monorok_scene::EngineAssetStore,
        world: &monorok_ecs::World,
        want_modern: bool,
        width: u32,
        height: u32,
        present_to_swapchain: bool,
    ) -> Option<bool> {
        let extent_changed = self.built_extent != (width, height);
        let topology_changed = self.built_generation != store.topology_generation();
        let mode_changed = self.built_modern_mode != want_modern;

        if extent_changed && !mode_changed {
            if want_modern {
                if let Some(ref mut mpipe) = self.modern_pipeline {
                    if mpipe.resize_attachments(width, height).is_ok() {
                        self.built_extent = (width, height);
                        self.prev_view_proj = None;
                    } else {
                        self.modern_pipeline = None;
                    }
                }
            } else if let Some(ref mut pipe) = self.pipeline {
                if pipe.resize_attachments(width, height).is_ok() {
                    self.built_extent = (width, height);
                    self.prev_view_proj = None;
                } else {
                    self.pipeline = None;
                }
            }
        }

        let mut need_full_rebuild = if want_modern {
            self.modern_pipeline.is_none() || mode_changed
        } else {
            self.pipeline.is_none() || mode_changed
        };
        if !need_full_rebuild && topology_changed {
            let streamed = if want_modern {
                self.try_append_modern_topology(store)
            } else {
                self.try_append_rt_topology(store, world)
            };
            if !streamed {
                need_full_rebuild = true;
            }
        }
        if need_full_rebuild {
            self.rebuild_vulkan_pipeline(
                vk_gpu,
                store,
                world,
                want_modern,
                width,
                height,
                present_to_swapchain,
                extent_changed,
                mode_changed,
            );
        }

        store.set_xray_particles_gpu_supported(
            !want_modern
                && self
                    .pipeline
                    .as_ref()
                    .is_some_and(monorok_rhi_vk::VulkanRenderer::has_xray_gpu_particles),
        );
        let gpu_vfx_ready = if want_modern {
            self.modern_pipeline
                .as_ref()
                .is_some_and(monorok_rhi_vk::VulkanModernRasterPipeline::has_gpu_vfx_pool)
        } else {
            self.pipeline
                .as_ref()
                .is_some_and(monorok_rhi_vk::VulkanRenderer::has_gpu_vfx_pool)
        };
        store.set_gpu_vfx_engaged(gpu_vfx_ready);

        let active_ready = if want_modern {
            self.modern_pipeline.is_some()
        } else {
            self.pipeline.is_some()
        };
        active_ready.then_some(gpu_vfx_ready)
    }
}
