use monorok_core::{CompressedTextureAsset, CompressedTextureFormat, CompressedTextureMip};
use monorok_rhi::{
    GpuXrayParticleCollisionTables, GpuXrayParticleDispatch, GpuXrayParticlePoolClear,
    GpuXrayParticleQuadSpan, GpuXrayParticleStaticTables,
};

use super::{
    EngineAssetStore, GpuSkinStreamData, OverlayLayerDesc, RuntimeMaterialDesc, RuntimeTerrainDesc,
    RuntimeTextureAsset, SurfaceInteractionStamp,
};

impl EngineAssetStore {
    /// Drains dirty texture IDs into `out` while retaining `self.dirty_textures` capacity (`GEN-008`).
    pub fn drain_dirty_textures_into(&mut self, out: &mut Vec<u32>) {
        out.clear();
        out.append(&mut self.dirty_textures);
    }

    pub fn register_rgba8_texture(&mut self, width: u32, height: u32, rgba8: Vec<u8>) -> u32 {
        let id = self.textures.len() as u32;
        self.textures.push(RuntimeTextureAsset {
            width: width.max(1),
            height: height.max(1),
            rgba8,
        });
        self.topology_generation = self.topology_generation.wrapping_add(1);
        id
    }

    pub fn update_rgba8_texture(
        &mut self,
        texture_id: u32,
        width: u32,
        height: u32,
        rgba8: Vec<u8>,
    ) -> bool {
        let Some(entry) = self.textures.get_mut(texture_id as usize) else {
            return false;
        };
        entry.width = width.max(1);
        entry.height = height.max(1);
        entry.rgba8 = rgba8;
        if !self.dirty_textures.contains(&texture_id) {
            self.dirty_textures.push(texture_id);
        }
        true
    }

    pub fn take_dirty_textures(&mut self) -> Vec<u32> {
        std::mem::take(&mut self.dirty_textures)
    }

    /// Registers a high-resolution (`<= 1024×1024`) 2D UI sprite or bitmap font sheet into the
    /// dedicated `gUiHiResAtlas` without perturbing `topology_generation` or 3D `gPbrAtlas` tiles.
    pub fn register_ui_rgba8_texture(&mut self, width: u32, height: u32, rgba8: Vec<u8>) -> u32 {
        let id = self.ui_textures.len() as u32;
        self.ui_textures.push(RuntimeTextureAsset {
            width: width.max(1),
            height: height.max(1),
            rgba8,
        });
        Self::UI_TEXTURE_ID_FLAG | id
    }

    /// Updates an existing `gUiHiResAtlas` texture (e.g. `.ogm` FMV video playback) in place.
    pub fn update_ui_rgba8_texture(
        &mut self,
        texture_id: u32,
        width: u32,
        height: u32,
        rgba8: Vec<u8>,
    ) -> bool {
        let slot = texture_id & !Self::UI_TEXTURE_ID_FLAG;
        let Some(entry) = self.ui_textures.get_mut(slot as usize) else {
            return false;
        };
        entry.width = width.max(1);
        entry.height = height.max(1);
        entry.rgba8 = rgba8;
        if !self.dirty_ui_textures.contains(&slot) {
            self.dirty_ui_textures.push(slot);
        }
        true
    }

    /// Streams a borrowed `RGBA8` video/procedural frame (`e.g. VideoStreamDecoder::decode_next_frame`)
    /// into either a 3D PBR monitor texture or a `UI_TEXTURE_ID_FLAG` UI texture in-place with
    /// **zero heap allocations** whenever byte capacity matches (`AST-007`, `GEN-008`).
    pub fn stream_rgba8_texture_slice(
        &mut self,
        texture_id: u32,
        width: u32,
        height: u32,
        rgba8: &[u8],
    ) -> bool {
        if (texture_id & Self::UI_TEXTURE_ID_FLAG) != 0 {
            let slot = texture_id & !Self::UI_TEXTURE_ID_FLAG;
            let Some(entry) = self.ui_textures.get_mut(slot as usize) else {
                return false;
            };
            entry.width = width.max(1);
            entry.height = height.max(1);
            entry.rgba8.clear();
            entry.rgba8.extend_from_slice(rgba8);
            if !self.dirty_ui_textures.contains(&slot) {
                self.dirty_ui_textures.push(slot);
            }
            true
        } else {
            let Some(entry) = self.textures.get_mut(texture_id as usize) else {
                return false;
            };
            entry.width = width.max(1);
            entry.height = height.max(1);
            entry.rgba8.clear();
            entry.rgba8.extend_from_slice(rgba8);
            if !self.dirty_textures.contains(&texture_id) {
                self.dirty_textures.push(texture_id);
            }
            true
        }
    }

    /// Drains dirty UI texture slot indices into `out` while retaining capacity.
    pub fn drain_dirty_ui_textures_into(&mut self, out: &mut Vec<u32>) {
        out.clear();
        out.append(&mut self.dirty_ui_textures);
    }

    /// Registers a `512×512` mipmapped high-detail 3D material texture into `gHiResPbrArray`
    /// without consuming `256×256` `gPbrAtlas` tiles or perturbing `topology_generation`.
    pub fn register_hires_3d_rgba8_texture(
        &mut self,
        width: u32,
        height: u32,
        rgba8: Vec<u8>,
    ) -> u32 {
        let id = self.hires_3d_textures.len() as u32;
        self.hires_3d_textures.push(RuntimeTextureAsset {
            width: width.max(1),
            height: height.max(1),
            rgba8,
        });
        Self::HIRES_3D_TEXTURE_ID_FLAG | id
    }

    pub fn update_hires_3d_rgba8_texture(
        &mut self,
        texture_id: u32,
        width: u32,
        height: u32,
        rgba8: Vec<u8>,
    ) -> bool {
        let slot = texture_id & !Self::HIRES_3D_TEXTURE_ID_FLAG;
        let Some(entry) = self.hires_3d_textures.get_mut(slot as usize) else {
            return false;
        };
        entry.width = width.max(1);
        entry.height = height.max(1);
        entry.rgba8 = rgba8;
        if !self.dirty_hires_3d_textures.contains(&slot) {
            self.dirty_hires_3d_textures.push(slot);
        }
        true
    }

    #[must_use]
    pub fn hires_3d_texture_count(&self) -> usize {
        self.hires_3d_textures.len()
    }

    #[must_use]
    pub fn hires_3d_textures(&self) -> &[RuntimeTextureAsset] {
        &self.hires_3d_textures
    }

    pub fn drain_dirty_hires_3d_textures_into(&mut self, out: &mut Vec<u32>) {
        out.clear();
        out.append(&mut self.dirty_hires_3d_textures);
    }

    /// Registers a variable-resolution (`up to 4096×4096`), multi-mip (`1..=13`) hardware
    /// block-compressed (`BC1`–`BC7`) or uncompressed (`RGBA8`/`BGRA8`) 2D texture in `gBindlessTextures`
    /// without perturbing `topology_generation`.
    pub fn register_compressed_texture(&mut self, mut asset: CompressedTextureAsset) -> u32 {
        asset.width = asset.width.max(1);
        asset.height = asset.height.max(1);
        let id = self.compressed_textures.len() as u32;
        self.compressed_textures.push(asset);
        Self::BINDLESS_TEXTURE_ID_FLAG | id
    }

    /// Replaces a resident bindless 2D texture in `gBindlessTextures` at runtime.
    pub fn update_compressed_texture(
        &mut self,
        texture_id: u32,
        mut asset: CompressedTextureAsset,
    ) -> bool {
        let slot = texture_id & !Self::BINDLESS_TEXTURE_ID_FLAG;
        let Some(entry) = self.compressed_textures.get_mut(slot as usize) else {
            return false;
        };
        asset.width = asset.width.max(1);
        asset.height = asset.height.max(1);
        *entry = asset;
        if !self.dirty_compressed_textures.contains(&slot) {
            self.dirty_compressed_textures.push(slot);
        }
        true
    }

    #[must_use]
    pub fn compressed_texture_count(&self) -> usize {
        self.compressed_textures.len()
    }

    #[must_use]
    pub fn compressed_textures(&self) -> &[CompressedTextureAsset] {
        &self.compressed_textures
    }

    pub fn drain_dirty_compressed_textures_into(&mut self, out: &mut Vec<u32>) {
        out.clear();
        out.append(&mut self.dirty_compressed_textures);
    }

    /// Clears all resident bindless 2D textures (e.g. when transitioning between levels).
    pub fn clear_compressed_textures(&mut self) {
        self.compressed_textures.clear();
        self.dirty_compressed_textures.clear();
        self.topology_generation = self.topology_generation.wrapping_add(1);
    }

    /// Enqueues a GPU compute X-Ray particle simulation + deformable `BLAS` quad-expansion packet.
    pub fn queue_xray_particle_dispatch(&mut self, dispatch: GpuXrayParticleDispatch) {
        self.xray_particle_dispatches.push(dispatch);
    }

    /// Drains queued GPU compute X-Ray particle simulation packets into `out`.
    pub fn drain_xray_particle_dispatches_into(&mut self, out: &mut Vec<GpuXrayParticleDispatch>) {
        out.clear();
        out.append(&mut self.xray_particle_dispatches);
    }

    /// Stores the latest readback player status array (`1` = active, `0` = finished) for `epoch`.
    pub fn set_xray_particle_status(&mut self, epoch: u64, status: &[u32]) {
        self.xray_particle_status_epoch = epoch;
        self.xray_particle_status.clear();
        self.xray_particle_status.extend_from_slice(status);
    }

    /// Returns the most recently completed GPU particle player status array if its `epoch` matches.
    #[must_use]
    pub fn latest_xray_particle_status(&self, epoch: u64) -> Option<&[u32]> {
        (self.xray_particle_status_epoch == epoch && !self.xray_particle_status.is_empty())
            .then_some(self.xray_particle_status.as_slice())
    }

    #[must_use]
    pub const fn xray_particles_gpu_supported(&self) -> bool {
        self.xray_particles_gpu_supported
    }

    pub fn set_xray_particles_gpu_supported(&mut self, supported: bool) {
        self.xray_particles_gpu_supported = supported;
    }

    #[allow(dead_code)]
    const fn _reexport_core_types_marker(
        _f: Option<CompressedTextureFormat>,
        _m: Option<&CompressedTextureMip>,
        _s: Option<&GpuXrayParticleStaticTables>,
        _c: Option<&GpuXrayParticleCollisionTables>,
        _q: Option<GpuXrayParticleQuadSpan>,
        _p: Option<GpuXrayParticlePoolClear>,
    ) {
    }

    /// Sets one of the dual weather skybox horizontal `6×1` cubemap strips (`slot = 0` or `1`,
    /// faces ordered `[+X, -X, +Y, -Y, +Z, -Z]` in right-handed world space) without rebuilding BLASes.
    pub fn set_sky_cubemap_strip(
        &mut self,
        slot: usize,
        width: u32,
        height: u32,
        rgba8: Vec<u8>,
    ) -> bool {
        if slot >= 2
            || width < 6
            || height == 0
            || rgba8.len() < (width as usize) * (height as usize) * 4
        {
            return false;
        }
        self.sky_cubemap_strips[slot] = Some(RuntimeTextureAsset {
            width,
            height,
            rgba8,
        });
        self.sky_cubemap_dirty[slot] = true;
        true
    }

    pub fn clear_sky_cubemaps(&mut self) {
        self.sky_cubemap_strips = [None, None];
        self.sky_cubemap_dirty = [false, false];
    }

    #[must_use]
    pub fn sky_cubemap_strip(&self, slot: usize) -> Option<&RuntimeTextureAsset> {
        self.sky_cubemap_strips.get(slot).and_then(Option::as_ref)
    }

    pub fn take_sky_cubemap_dirty(&mut self, slot: usize) -> bool {
        if slot >= 2 {
            return false;
        }
        let d = self.sky_cubemap_dirty[slot];
        self.sky_cubemap_dirty[slot] = false;
        d
    }

    /// Sets the 2D scrolling weather cloud layer texture (`gSkyCloudsTex`).
    pub fn set_sky_clouds_rgba8(&mut self, width: u32, height: u32, rgba8: Vec<u8>) -> bool {
        if width == 0 || height == 0 || rgba8.len() < (width as usize) * (height as usize) * 4 {
            return false;
        }
        self.sky_clouds_texture = Some(RuntimeTextureAsset {
            width,
            height,
            rgba8,
        });
        self.sky_clouds_dirty = true;
        true
    }

    pub fn clear_sky_clouds(&mut self) {
        self.sky_clouds_texture = None;
        self.sky_clouds_dirty = false;
    }

    #[must_use]
    pub fn sky_clouds_texture(&self) -> Option<&RuntimeTextureAsset> {
        self.sky_clouds_texture.as_ref()
    }

    pub fn take_sky_clouds_dirty(&mut self) -> bool {
        let d = self.sky_clouds_dirty;
        self.sky_clouds_dirty = false;
        d
    }

    /// Registers bind-pose vertex attributes and skin weights for inline zero-readback GPU compute
    /// skinning (`csSkinVerticesBatch`) on `mesh_asset_id`.
    pub fn register_gpu_skin_stream(
        &mut self,
        mesh_asset_id: u32,
        bind_positions: Vec<[f32; 3]>,
        bind_normals: Vec<[f32; 3]>,
        bind_uvs: Vec<[f32; 2]>,
        bone_indices: Vec<[u32; 4]>,
        bone_weights: Vec<[f32; 4]>,
    ) -> bool {
        let v_len = bind_positions.len();
        if v_len == 0
            || bind_normals.len() != v_len
            || bind_uvs.len() != v_len
            || bone_indices.len() != v_len
            || bone_weights.len() != v_len
        {
            return false;
        }
        let Some(mesh) = self.meshes.get(&mesh_asset_id) else {
            return false;
        };
        if !mesh.deformable || mesh.positions.len() != v_len {
            return false;
        }
        self.gpu_skin_streams.insert(
            mesh_asset_id,
            GpuSkinStreamData {
                bind_positions,
                bind_normals,
                bind_uvs,
                bone_indices,
                bone_weights,
                curr_bones: Vec::new(),
                prev_bones: Vec::new(),
            },
        );
        true
    }

    /// Streams current and previous-frame column-major `4×4` bone palettes for `mesh_asset_id`
    /// without running CPU vertex loops; `VulkanRenderer` skins `gBatchBindVerts` directly on GPU!
    pub fn update_gpu_skin_bones(
        &mut self,
        mesh_asset_id: u32,
        curr_bones: &[[[f32; 4]; 4]],
        prev_bones: &[[[f32; 4]; 4]],
    ) -> bool {
        if curr_bones.is_empty() || prev_bones.len() != curr_bones.len() {
            return false;
        }
        let Some(stream) = self.gpu_skin_streams.get_mut(&mesh_asset_id) else {
            return false;
        };
        stream.curr_bones.clear();
        stream.curr_bones.extend_from_slice(curr_bones);
        stream.prev_bones.clear();
        stream.prev_bones.extend_from_slice(prev_bones);
        self.dirty_deformable_meshes.insert(mesh_asset_id);
        true
    }

    pub fn set_overlay_rgba8(
        &mut self,
        width: u32,
        height: u32,
        dst_rect: [u32; 4],
        letterbox_bars: bool,
        rgba8: Vec<u8>,
    ) {
        self.overlay_layer = Some(OverlayLayerDesc {
            width,
            height,
            dst_rect,
            letterbox_bars,
            rgba8,
        });
    }

    pub fn clear_overlay_rgba8(&mut self) {
        self.overlay_layer = None;
    }

    #[must_use]
    pub fn overlay_rgba8(&self) -> Option<&OverlayLayerDesc> {
        self.overlay_layer.as_ref()
    }

    pub fn register_material(&mut self, mat: RuntimeMaterialDesc) -> u32 {
        let slot = self.materials.len() as u32;
        self.materials.push(mat);
        self.topology_generation = self.topology_generation.wrapping_add(1);
        slot
    }

    pub fn update_material(&mut self, slot: u32, mat: RuntimeMaterialDesc) -> bool {
        let Some(dst) = self.materials.get_mut(slot as usize) else {
            return false;
        };
        *dst = mat;
        self.materials_dirty = true;
        true
    }

    #[must_use]
    pub fn surface_stamps(&self) -> &[SurfaceInteractionStamp] {
        &self.surface_stamps
    }

    pub fn clear_surface_stamps(&mut self) {
        self.surface_stamps.clear();
    }

    pub fn push_surface_stamp(&mut self, stamp: SurfaceInteractionStamp) {
        if stamp.is_sonar_wavefront {
            if self.surface_stamps.len() >= 32 {
                self.surface_stamps.remove(0);
            }
            self.surface_stamps.push(stamp);
            return;
        }
        if stamp.is_snow_track {
            if let Some(existing) = self.surface_stamps.iter_mut().rev().find(|s| {
                s.is_snow_track
                    && !s.is_sonar_wavefront
                    && (s.position - stamp.position).length_sq() < 0.12
            }) {
                existing.strength = existing.strength.max(stamp.strength);
                existing.radius_m = existing.radius_m.max(stamp.radius_m);
                existing.age_sec = existing.age_sec.min(stamp.age_sec);
                return;
            }
        } else if let Some(existing) = self.surface_stamps.iter_mut().rev().find(|s| {
            !s.is_snow_track
                && !s.is_sonar_wavefront
                && s.age_sec < 0.16
                && (s.position - stamp.position).length_sq() < 0.16
        }) {
            existing.strength = existing.strength.max(stamp.strength);
            return;
        }
        if self.surface_stamps.len() >= 32 {
            self.surface_stamps.remove(0);
        }
        self.surface_stamps.push(stamp);
    }

    pub fn step_surface_stamps(&mut self, dt_sec: f32) {
        if self.surface_stamps.is_empty() || dt_sec <= 0.0 {
            return;
        }
        for s in &mut self.surface_stamps {
            s.age_sec += dt_sec;
        }
        self.surface_stamps.retain(|s| {
            let max_age = if s.is_sonar_wavefront {
                2.6
            } else if s.is_snow_track {
                18.0
            } else {
                4.2
            };
            s.age_sec < max_age
        });
    }

    pub fn take_materials_dirty(&mut self) -> bool {
        let dirty = self.materials_dirty;
        self.materials_dirty = false;
        dirty
    }

    #[must_use]
    pub const fn gpu_compute_skinning_enabled(&self) -> bool {
        self.use_gpu_compute_skinning
    }

    pub fn set_gpu_compute_skinning_enabled(&mut self, enabled: bool) {
        self.use_gpu_compute_skinning = enabled;
    }

    #[must_use]
    pub const fn force_modern_raster_tier(&self) -> bool {
        self.force_modern_raster_tier
    }

    /// Forces `WindowedPersistentGpuCache` onto the non-RT GPU Compute `Visibility64` + `Hi-Z` +
    /// Clustered GGX PBR `Modern` rasterizer tier even on ray-tracing hardware (`REN-M01`..`REN-M05`).
    pub fn set_force_modern_raster_tier(&mut self, enabled: bool) {
        self.force_modern_raster_tier = enabled;
    }

    #[must_use]
    pub const fn bc7_material_array_enabled(&self) -> bool {
        self.use_bc7_material_array
    }

    pub fn set_bc7_material_array_enabled(&mut self, enabled: bool) {
        self.use_bc7_material_array = enabled;
    }

    #[must_use]
    pub fn gpu_skin_stream(&self, mesh_asset_id: u32) -> Option<&GpuSkinStreamData> {
        self.gpu_skin_streams.get(&mesh_asset_id)
    }

    #[must_use]
    pub const fn terrain(&self) -> Option<&RuntimeTerrainDesc> {
        self.active_terrain.as_ref()
    }
}
