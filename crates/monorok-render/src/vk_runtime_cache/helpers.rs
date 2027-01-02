use std::collections::BTreeSet;

pub(super) fn fill_gpu_mesh_scratch(
    scratch: &mut Vec<monorok_rhi_vk::GpuRtMeshAsset>,
    slot_idx: usize,
    m: &monorok_scene::RuntimeMeshAsset,
) {
    if slot_idx < scratch.len() {
        let dst = &mut scratch[slot_idx];
        dst.positions.clear();
        dst.positions.extend_from_slice(&m.positions);
        dst.normals.clear();
        dst.normals.extend_from_slice(&m.normals);
        dst.uvs.clear();
        dst.uvs.extend_from_slice(&m.uvs);
        dst.indices.clear();
        dst.indices.extend_from_slice(&m.indices);
    } else {
        scratch.push(monorok_rhi_vk::GpuRtMeshAsset {
            positions: m.positions.clone(),
            normals: m.normals.clone(),
            uvs: m.uvs.clone(),
            indices: m.indices.clone(),
        });
    }
}

pub(super) fn encode_store_gpu_materials_into(
    store: &monorok_scene::EngineAssetStore,
    tex_slot_to_tile: &[u32],
    hires_cap: u32,
    bindless_cap: u32,
    out: &mut Vec<monorok_rhi_vk::GpuMaterial>,
) {
    let resolve_mat_tex = |ts: u32| -> Option<u32> {
        if (ts & monorok_scene::EngineAssetStore::BINDLESS_TEXTURE_ID_FLAG) != 0 {
            let slot = ts & !monorok_scene::EngineAssetStore::BINDLESS_TEXTURE_ID_FLAG;
            (slot < bindless_cap).then_some(monorok_rhi_vk::BINDLESS_3D_TILE_OFFSET + slot)
        } else if (ts & monorok_scene::EngineAssetStore::HIRES_3D_TEXTURE_ID_FLAG) != 0 {
            let slot = ts & !monorok_scene::EngineAssetStore::HIRES_3D_TEXTURE_ID_FLAG;
            (slot < hires_cap).then_some(monorok_rhi_vk::HIRES_3D_TILE_OFFSET + slot)
        } else {
            tex_slot_to_tile.get(ts as usize).copied()
        }
    };
    out.clear();
    out.reserve(store.materials().len());
    for (idx, mat) in store.materials().iter().enumerate() {
        let albedo_tile = mat
            .albedo_texture
            .and_then(resolve_mat_tex)
            .unwrap_or(if idx == 0 {
                0
            } else {
                monorok_rhi_vk::PbrAtlasPacker::TILE_WHITE_ALBEDO
            });
        let normal_tile = mat.normal_texture.and_then(resolve_mat_tex).unwrap_or(
            if mat.albedo_texture.is_none() && idx == 0 {
                1
            } else {
                monorok_rhi_vk::PbrAtlasPacker::TILE_FLAT_NORMAL
            },
        );
        let mr_tile = mat
            .metallic_roughness_texture
            .and_then(resolve_mat_tex)
            .unwrap_or(monorok_rhi_vk::PbrAtlasPacker::TILE_NEUTRAL_MR);
        let is_glass = mat.base_color[3] < 0.98 && mat.alpha_cutoff <= 0.0;
        let slot_w = if is_glass {
            mat.ior.clamp(1.01, 2.65)
        } else {
            mat.subsurface
        };
        let resolve_detail = |opt: Option<u32>| -> u32 {
            opt.and_then(resolve_mat_tex)
                .unwrap_or(monorok_rhi_vk::PbrAtlasPacker::TILE_WHITE_ALBEDO)
        };
        let mask_tile_plus_1 = mat
            .splat_mask_texture
            .and_then(resolve_mat_tex)
            .map_or(0.0, |t| (t + 1) as f32);
        out.push(monorok_rhi_vk::GpuMaterial {
            base_color: mat.base_color,
            emissive_metallic: [
                mat.emissive[0],
                mat.emissive[1],
                mat.emissive[2],
                mat.metallic,
            ],
            rough_uv_cutoff_coat: [mat.roughness, mat.uv_scale, mat.alpha_cutoff, mat.clearcoat],
            coat_rough_sheen_subsurf: [
                mat.clearcoat_roughness,
                mat.sheen_roughness,
                mat.sheen_intensity,
                slot_w,
            ],
            tiles: [
                albedo_tile,
                normal_tile,
                mr_tile,
                monorok_rhi_vk::pack_material_optical_flags(
                    false,
                    mat.thin_film_iridescence,
                    mat.thin_film_thickness_nm,
                    mat.spectral_dispersion,
                ),
            ],
            splat_detail_tiles: [
                resolve_detail(mat.splat_detail_textures[0]),
                resolve_detail(mat.splat_detail_textures[1]),
                resolve_detail(mat.splat_detail_textures[2]),
                resolve_detail(mat.splat_detail_textures[3]),
            ],
            splat_params: [
                mask_tile_plus_1,
                mat.splat_detail_scale.max(0.05),
                mat.splat_uv_per_metre.max(0.0),
                f32::from(mat.particle_blend_mode),
            ],
        });
    }
}

pub(super) fn collect_cutout_mesh_ids_into(
    store: &monorok_scene::EngineAssetStore,
    world: &monorok_ecs::World,
    out: &mut BTreeSet<u32>,
) {
    let mats = store.materials();
    let max_mat_idx = mats.len().saturating_sub(1);
    out.clear();
    for (_, r) in world.renderables.iter() {
        let m_idx = (r.material_slot as usize).min(max_mat_idx);
        if mats
            .get(m_idx)
            .is_some_and(|m| m.alpha_cutoff > 0.0 || m.particle_blend_mode != 0)
        {
            out.insert(r.meshlet_asset_id);
        }
    }
}

pub(super) fn upload_initial_rt_store_assets(
    pipe: &mut monorok_rhi_vk::VulkanRenderer,
    store: &monorok_scene::EngineAssetStore,
) -> usize {
    let mut initial_ui_uploaded = 0usize;
    let ui_cap = pipe.ui_tile_capacity() as usize;
    if !store.ui_textures().is_empty() && ui_cap > 0 {
        let ui_batch: Vec<(u32, u32, &[u8])> = store
            .ui_textures()
            .iter()
            .take(ui_cap)
            .map(|t| (t.width, t.height, t.rgba8.as_slice()))
            .collect();
        if pipe.upload_ui_tiles_batch(&ui_batch).is_ok() {
            initial_ui_uploaded = ui_batch.len();
        }
    }
    let hr_cap = pipe.hires_3d_layer_capacity() as usize;
    if !store.hires_3d_textures().is_empty() {
        let batch: Vec<(u32, u32, &[u8])> = store
            .hires_3d_textures()
            .iter()
            .take(hr_cap)
            .map(|t| (t.width, t.height, t.rgba8.as_slice()))
            .collect();
        let _ = pipe.upload_hires_3d_layers_batch(&batch);
    }
    let b_cap = pipe.bindless_3d_texture_capacity() as usize;
    if !store.compressed_textures().is_empty() {
        let b_refs: Vec<&monorok_rhi_vk::CompressedTextureAsset> =
            store.compressed_textures().iter().take(b_cap).collect();
        let _ = pipe.upload_bindless_textures_batch(0, &b_refs);
    }
    for slot_i in 0..2 {
        if let Some(st) = store.sky_cubemap_strip(slot_i) {
            let _ = pipe.update_sky_cubemap_strip(slot_i, st.width, st.height, &st.rgba8);
        }
    }
    if let Some(ct) = store.sky_clouds_texture() {
        let _ = pipe.update_sky_clouds_image(ct.width, ct.height, &ct.rgba8);
    }
    initial_ui_uploaded
}
