//! Scene environment (`SceneEnvironment`) and runtime mesh, multi-lobe Disney PBR material,
//! texture, surface interaction stamp, and skeletal animation rig store (`EngineAssetStore`)
//! (`API-004`, `REN-H02`..`REN-H06`, `ANIM-003`).

mod deformable;
mod materials;
mod mesh_asset;
#[cfg(test)]
mod tests;
mod textures;
mod types;
mod world_sim;

pub use materials::RuntimeMaterialDesc;
pub use mesh_asset::RuntimeMeshAsset;
#[cfg(feature = "animation")]
pub use types::RuntimeSkinnedRig;
pub use types::{
    AnomalyGustCenter, CustomGpuComputePassDesc, DirectGpuInstanceDesc, FoliageWindMeshStream,
    GpuSkinStreamData, MeshLodStep, OverlayLayerDesc, RuntimeFoliageLayerDesc, RuntimeTerrainDesc,
    RuntimeTextureAsset, RuntimeVfxEmitterDesc, SceneEnvironment, SurfaceInteractionStamp,
};

use std::collections::{BTreeMap, BTreeSet};

use monorok_core::CompressedTextureAsset;
use monorok_math::Vec3;
use monorok_rhi::GpuXrayParticleDispatch;

use types::{FoliageBladeSeed, RuntimeVfxEmitterState};

/// Retains runtime meshes, Disney PBR materials, decoded `RGBA8` textures, skeletal rigs, and
/// coupled physics surface interaction stamps.
#[derive(Clone, Debug)]
#[allow(clippy::struct_excessive_bools)]
pub struct EngineAssetStore {
    meshes: BTreeMap<u32, RuntimeMeshAsset>,
    mesh_bounding_spheres: BTreeMap<u32, (Vec3, f32)>,
    mesh_bind_bounding_spheres: BTreeMap<u32, (Vec3, f32)>,
    mesh_lod_chains: BTreeMap<u32, Vec<MeshLodStep>>,
    prev_deformable_positions: BTreeMap<u32, Vec<[f32; 3]>>,
    deformable_vertex_colors: BTreeMap<u32, Vec<u32>>,
    deformable_color_scratch: Vec<[f32; 4]>,
    materials: Vec<RuntimeMaterialDesc>,
    textures: Vec<RuntimeTextureAsset>,
    ui_textures: Vec<RuntimeTextureAsset>,
    hires_3d_textures: Vec<RuntimeTextureAsset>,
    compressed_textures: Vec<CompressedTextureAsset>,
    sky_cubemap_strips: [Option<RuntimeTextureAsset>; 2],
    sky_clouds_texture: Option<RuntimeTextureAsset>,
    surface_stamps: Vec<SurfaceInteractionStamp>,
    overlay_layer: Option<OverlayLayerDesc>,
    gpu_skin_streams: BTreeMap<u32, GpuSkinStreamData>,
    foliage_wind_streams: BTreeMap<u32, FoliageWindMeshStream>,
    anomaly_gust_centers: Vec<AnomalyGustCenter>,
    xray_particle_dispatches: Vec<GpuXrayParticleDispatch>,
    xray_particle_status: Vec<u32>,
    xray_particle_status_epoch: u64,
    xray_particles_gpu_supported: bool,
    custom_compute_passes: Vec<CustomGpuComputePassDesc>,
    projected_decals: Vec<monorok_rhi::GpuDecalCmd>,
    decal_ring_cursor: usize,
    fog_volumes: Vec<monorok_rhi::GpuFogVolume>,
    vsm_shadows_enabled: bool,
    active_terrain: Option<RuntimeTerrainDesc>,
    foliage_layers: Vec<(RuntimeFoliageLayerDesc, Vec<FoliageBladeSeed>)>,
    vfx_emitters: Vec<RuntimeVfxEmitterState>,
    gpu_vfx_pool_cursor: u32,
    gpu_vfx_last_dt_sec: f32,
    gpu_vfx_engaged: bool,
    gpu_vfx_pool_reset_pending: bool,
    use_gpu_compute_skinning: bool,
    use_bc7_material_array: bool,
    force_modern_raster_tier: bool,
    render_scale: f32,
    fsr_sharpness: f32,
    streaming_upload_budget_bytes: usize,
    #[cfg(feature = "animation")]
    skinned_rigs: BTreeMap<u32, RuntimeSkinnedRig>,
    #[cfg(feature = "animation")]
    skin_local_pose_scratch: Vec<monorok_ecs::Transform>,
    #[cfg(feature = "animation")]
    skin_model_pose_scratch: Vec<monorok_ecs::Transform>,
    #[cfg(feature = "animation")]
    skin_palette_scratch: Vec<monorok_math::Mat4>,
    dirty_deformable_meshes: BTreeSet<u32>,
    dirty_deformable_full_rebuild: BTreeSet<u32>,
    dirty_textures: Vec<u32>,
    dirty_ui_textures: Vec<u32>,
    dirty_hires_3d_textures: Vec<u32>,
    dirty_compressed_textures: Vec<u32>,
    sky_cubemap_dirty: [bool; 2],
    sky_clouds_dirty: bool,
    materials_dirty: bool,
    topology_generation: u64,
}

impl Default for EngineAssetStore {
    fn default() -> Self {
        let mut meshes = BTreeMap::new();
        let mut mesh_bounding_spheres = BTreeMap::new();
        let cube = RuntimeMeshAsset::unit_cube();
        let cube_bs = cube.compute_bounding_sphere();
        meshes.insert(0, cube.clone());
        meshes.insert(1, cube);
        mesh_bounding_spheres.insert(0, cube_bs);
        mesh_bounding_spheres.insert(1, cube_bs);
        let materials = vec![
            RuntimeMaterialDesc::default(),
            RuntimeMaterialDesc {
                base_color: [0.95, 0.78, 0.35, 1.0],
                emissive: [0.04, 0.02, 0.0],
                metallic: 0.80,
                roughness: 0.28,
                clearcoat: 0.35,
                clearcoat_roughness: 0.10,
                ..RuntimeMaterialDesc::default()
            },
        ];
        Self {
            meshes,
            mesh_bounding_spheres: mesh_bounding_spheres.clone(),
            mesh_bind_bounding_spheres: mesh_bounding_spheres,
            mesh_lod_chains: BTreeMap::new(),
            prev_deformable_positions: BTreeMap::new(),
            deformable_vertex_colors: BTreeMap::new(),
            deformable_color_scratch: Vec::new(),
            materials,
            textures: Vec::new(),
            ui_textures: Vec::new(),
            hires_3d_textures: Vec::new(),
            compressed_textures: Vec::new(),
            sky_cubemap_strips: [None, None],
            sky_clouds_texture: None,
            surface_stamps: Vec::new(),
            overlay_layer: None,
            gpu_skin_streams: BTreeMap::new(),
            foliage_wind_streams: BTreeMap::new(),
            anomaly_gust_centers: Vec::new(),
            xray_particle_dispatches: Vec::new(),
            xray_particle_status: Vec::new(),
            xray_particle_status_epoch: 0,
            xray_particles_gpu_supported: false,
            custom_compute_passes: Vec::new(),
            projected_decals: Vec::new(),
            decal_ring_cursor: 0,
            fog_volumes: Vec::new(),
            vsm_shadows_enabled: true,
            active_terrain: None,
            foliage_layers: Vec::new(),
            vfx_emitters: Vec::new(),
            gpu_vfx_pool_cursor: 0,
            gpu_vfx_last_dt_sec: 0.0,
            gpu_vfx_engaged: false,
            gpu_vfx_pool_reset_pending: true,
            use_gpu_compute_skinning: true,
            use_bc7_material_array: true,
            force_modern_raster_tier: false,
            render_scale: 1.0,
            fsr_sharpness: 0.25,
            streaming_upload_budget_bytes: 8 * 1024 * 1024,
            #[cfg(feature = "animation")]
            skinned_rigs: BTreeMap::new(),
            #[cfg(feature = "animation")]
            skin_local_pose_scratch: Vec::new(),
            #[cfg(feature = "animation")]
            skin_model_pose_scratch: Vec::new(),
            #[cfg(feature = "animation")]
            skin_palette_scratch: Vec::new(),
            dirty_deformable_meshes: BTreeSet::new(),
            dirty_deformable_full_rebuild: BTreeSet::new(),
            dirty_textures: Vec::new(),
            dirty_ui_textures: Vec::new(),
            dirty_hires_3d_textures: Vec::new(),
            dirty_compressed_textures: Vec::new(),
            sky_cubemap_dirty: [false, false],
            sky_clouds_dirty: false,
            materials_dirty: false,
            topology_generation: 1,
        }
    }
}

impl EngineAssetStore {
    /// Spawns a GPU projected `DBuffer` OBB decal (`scorch`, `bullet_hole`, `wet_puddle`, `crack`),
    /// recycling the oldest decal slot once [`monorok_rhi::MAX_GPU_DECALS`] (`512`) is reached.
    pub fn spawn_projected_decal(&mut self, decal: monorok_rhi::GpuDecalCmd) -> usize {
        if self.projected_decals.len() < monorok_rhi::MAX_GPU_DECALS {
            let slot = self.projected_decals.len();
            self.projected_decals.push(decal);
            slot
        } else {
            let slot = self.decal_ring_cursor % monorok_rhi::MAX_GPU_DECALS;
            self.projected_decals[slot] = decal;
            self.decal_ring_cursor = (slot + 1) % monorok_rhi::MAX_GPU_DECALS;
            slot
        }
    }

    /// Clears all active GPU projected `DBuffer` decals.
    pub fn clear_projected_decals(&mut self) {
        self.projected_decals.clear();
        self.decal_ring_cursor = 0;
    }

    /// Returns the active slice of GPU projected `DBuffer` decals (`<= 512`).
    #[must_use]
    pub fn projected_decals(&self) -> &[monorok_rhi::GpuDecalCmd] {
        &self.projected_decals
    }

    /// Replaces the active local 3D froxel volumetric fog / anomaly volumes (`<= 64`).
    pub fn set_fog_volumes(&mut self, mut volumes: Vec<monorok_rhi::GpuFogVolume>) {
        volumes.truncate(monorok_rhi::MAX_GPU_FOG_VOLUMES);
        self.fog_volumes = volumes;
    }

    /// Appends a local 3D froxel volumetric fog / anomaly volume if under [`monorok_rhi::MAX_GPU_FOG_VOLUMES`].
    pub fn push_fog_volume(&mut self, volume: monorok_rhi::GpuFogVolume) {
        if self.fog_volumes.len() < monorok_rhi::MAX_GPU_FOG_VOLUMES {
            self.fog_volumes.push(volume);
        }
    }

    /// Returns the active slice of local 3D froxel volumetric fog / anomaly volumes.
    #[must_use]
    pub fn fog_volumes(&self) -> &[monorok_rhi::GpuFogVolume] {
        &self.fog_volumes
    }

    /// Registers GPU compute foliage/grass wind bind-pose vertex metadata for a deformable foliage mesh.
    pub fn register_foliage_wind_stream(&mut self, stream: FoliageWindMeshStream) {
        self.foliage_wind_streams.insert(stream.mesh_id, stream);
    }

    /// Removes registered GPU foliage wind metadata for `mesh_id`.
    pub fn remove_foliage_wind_stream(&mut self, mesh_id: u32) {
        self.foliage_wind_streams.remove(&mesh_id);
    }

    /// Returns registered GPU foliage wind streams keyed by `mesh_id`.
    #[must_use]
    pub const fn foliage_wind_streams(&self) -> &BTreeMap<u32, FoliageWindMeshStream> {
        &self.foliage_wind_streams
    }

    /// Replaces the active anomaly/vortex wind gust centers (`<= 16`) affecting GPU foliage deformation.
    pub fn set_anomaly_gust_centers(&mut self, mut gusts: Vec<AnomalyGustCenter>) {
        gusts.truncate(16);
        self.anomaly_gust_centers = gusts;
    }

    /// Clears all active anomaly/vortex wind gust centers.
    pub fn clear_anomaly_gust_centers(&mut self) {
        self.anomaly_gust_centers.clear();
    }

    /// Returns the active anomaly/vortex wind gust centers.
    #[must_use]
    pub fn anomaly_gust_centers(&self) -> &[AnomalyGustCenter] {
        &self.anomaly_gust_centers
    }

    /// Enables or disables 4-cascade paged Virtual Shadow Maps (`VSM`) on the `Modern` raster tier.
    pub fn set_vsm_enabled(&mut self, enabled: bool) {
        self.vsm_shadows_enabled = enabled;
    }

    /// Returns whether 4-cascade paged Virtual Shadow Maps (`VSM`) are enabled.
    #[must_use]
    pub const fn vsm_enabled(&self) -> bool {
        self.vsm_shadows_enabled
    }

    /// Queues a domain-specific custom GPU compute pass for execution during the current frame.
    pub fn queue_custom_compute_pass(&mut self, pass: CustomGpuComputePassDesc) {
        self.custom_compute_passes.push(pass);
    }

    #[must_use]
    pub fn custom_compute_pass_count(&self) -> usize {
        self.custom_compute_passes.len()
    }

    pub fn drain_custom_compute_passes_into(&mut self, out: &mut Vec<CustomGpuComputePassDesc>) {
        out.clear();
        out.append(&mut self.custom_compute_passes);
    }
}

impl EngineAssetStore {
    /// Reserved mesh slot ID for [`Self::set_terrain`].
    pub const TERRAIN_MESH_ID: u32 = 0x7FFF_0000;
    /// Reserved mesh slot ID for the built-in crossed-blade grass tuft mesh.
    pub const FOLIAGE_TUFT_MESH_ID: u32 = 0x7FFF_0001;
    /// Reserved mesh slot ID for camera-facing 3D VFX billboard particles.
    pub const VFX_QUAD_MESH_ID: u32 = 0x7FFF_0002;
    /// High bit tagging a 2D UI sprite/font sheet stored in the dedicated high-resolution
    /// `1024×1024`-per-tile `gUiHiResAtlas` rather than the 3D `gPbrAtlas`.
    pub const UI_TEXTURE_ID_FLAG: u32 = 0x4000_0000;
    /// High bit tagging a high-resolution `512×512` mipmapped 3D material texture stored in
    /// `gHiResPbrArray` (`VK_IMAGE_VIEW_TYPE_2D_ARRAY` with hardware `REPEAT` wrapping).
    pub const HIRES_3D_TEXTURE_ID_FLAG: u32 = 0x2000_0000;
    /// High bit tagging a native variable-resolution (`up to 4K`), multi-mip (`BC1`–`BC7`/`RGBA8`)
    /// hardware bindless 2D texture stored in `gBindlessTextures[2048]`.
    pub const BINDLESS_TEXTURE_ID_FLAG: u32 = 0x1000_0000;

    #[must_use]
    pub const fn topology_generation(&self) -> u64 {
        self.topology_generation
    }

    /// Sets the dynamic 3D render resolution scale (`0.50..=1.0`, default `1.0`) for GPU `FSR`
    /// `EASU + RCAS` upsampling prior to native-resolution `UI`/`MSDF` compositing (`REN-H06`, `REN-M05`).
    pub fn set_render_scale(&mut self, scale: f32) {
        self.render_scale = scale.clamp(0.50, 1.0);
    }

    /// Returns the active 3D render resolution scale (`0.50..=1.0`).
    #[must_use]
    pub const fn render_scale(&self) -> f32 {
        self.render_scale
    }

    /// Sets the `FSR RCAS` contrast-adaptive sharpening strength (`0.0..=1.0`, default `0.25`).
    pub fn set_fsr_sharpness(&mut self, sharpness: f32) {
        self.fsr_sharpness = sharpness.clamp(0.0, 1.0);
    }

    /// Returns the active `FSR RCAS` sharpening strength (`0.0..=1.0`).
    #[must_use]
    pub const fn fsr_sharpness(&self) -> f32 {
        self.fsr_sharpness
    }

    /// Sets the per-frame GPU texture/material streaming upload byte budget (default `8 MiB`, min `64 KiB`).
    pub fn set_streaming_upload_budget_bytes(&mut self, bytes_per_frame: usize) {
        self.streaming_upload_budget_bytes = bytes_per_frame.max(64 * 1024);
    }

    /// Returns the active per-frame GPU streaming upload byte budget (`AST-009`).
    #[must_use]
    pub const fn streaming_upload_budget_bytes(&self) -> usize {
        self.streaming_upload_budget_bytes
    }

    #[must_use]
    pub fn mesh_count(&self) -> usize {
        self.meshes.len()
    }

    #[must_use]
    pub fn material_count(&self) -> usize {
        self.materials.len()
    }

    #[must_use]
    pub fn texture_count(&self) -> usize {
        self.textures.len()
    }

    #[must_use]
    pub fn ui_texture_count(&self) -> usize {
        self.ui_textures.len()
    }

    #[must_use]
    pub fn ui_textures(&self) -> &[RuntimeTextureAsset] {
        &self.ui_textures
    }

    #[must_use]
    pub fn meshes(&self) -> &BTreeMap<u32, RuntimeMeshAsset> {
        &self.meshes
    }

    #[must_use]
    pub fn prev_deformable_positions(&self, mesh_id: u32) -> Option<&[[f32; 3]]> {
        self.prev_deformable_positions
            .get(&mesh_id)
            .map(Vec::as_slice)
    }

    #[must_use]
    pub fn materials(&self) -> &[RuntimeMaterialDesc] {
        &self.materials
    }

    #[must_use]
    pub fn textures(&self) -> &[RuntimeTextureAsset] {
        &self.textures
    }
}
