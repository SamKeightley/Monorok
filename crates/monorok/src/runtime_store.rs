//! Runtime mesh, PBR material, and texture store (`EngineAssetStore`) plus automatic
//! `VulkanPersistentRtScene` + GPU UI/Sprite batch wiring for `Engine::run_windowed` (`REN-H05`, `REN-H06`).

use std::collections::BTreeMap;

/// Runtime triangle mesh registered on [`crate::EngineContext`] for hardware ray-traced rendering.
#[derive(Clone, Debug, PartialEq)]
pub struct RuntimeMeshAsset {
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub uvs: Vec<[f32; 2]>,
    pub indices: Vec<u32>,
    pub deformable: bool,
}

impl RuntimeMeshAsset {
    /// Unit `1m × 1m × 1m` box (`[-0.5, 0.5]^3`) with outward per-face normals and `[0, 1]` UVs.
    #[must_use]
    pub fn unit_cube() -> Self {
        let faces: [([f32; 3], [[f32; 3]; 4]); 6] = [
            (
                [0.0, 0.0, 1.0],
                [
                    [-0.5, -0.5, 0.5],
                    [0.5, -0.5, 0.5],
                    [0.5, 0.5, 0.5],
                    [-0.5, 0.5, 0.5],
                ],
            ),
            (
                [0.0, 0.0, -1.0],
                [
                    [0.5, -0.5, -0.5],
                    [-0.5, -0.5, -0.5],
                    [-0.5, 0.5, -0.5],
                    [0.5, 0.5, -0.5],
                ],
            ),
            (
                [1.0, 0.0, 0.0],
                [
                    [0.5, -0.5, 0.5],
                    [0.5, -0.5, -0.5],
                    [0.5, 0.5, -0.5],
                    [0.5, 0.5, 0.5],
                ],
            ),
            (
                [-1.0, 0.0, 0.0],
                [
                    [-0.5, -0.5, -0.5],
                    [-0.5, -0.5, 0.5],
                    [-0.5, 0.5, 0.5],
                    [-0.5, 0.5, -0.5],
                ],
            ),
            (
                [0.0, 1.0, 0.0],
                [
                    [-0.5, 0.5, 0.5],
                    [0.5, 0.5, 0.5],
                    [0.5, 0.5, -0.5],
                    [-0.5, 0.5, -0.5],
                ],
            ),
            (
                [0.0, -1.0, 0.0],
                [
                    [-0.5, -0.5, -0.5],
                    [0.5, -0.5, -0.5],
                    [0.5, -0.5, 0.5],
                    [-0.5, -0.5, 0.5],
                ],
            ),
        ];
        let mut positions = Vec::with_capacity(24);
        let mut normals = Vec::with_capacity(24);
        let mut uvs = Vec::with_capacity(24);
        let mut indices = Vec::with_capacity(36);
        for (n, quad) in faces {
            let base = positions.len() as u32;
            positions.extend_from_slice(&quad);
            normals.extend_from_slice(&[n; 4]);
            uvs.extend_from_slice(&[[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]]);
            indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
        }
        Self {
            positions,
            normals,
            uvs,
            indices,
            deformable: false,
        }
    }
}

/// Runtime metallic-roughness PBR material descriptor (`SHD-006`, `REN-H06`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RuntimeMaterialDesc {
    pub base_color: [f32; 4],
    pub emissive: [f32; 3],
    pub metallic: f32,
    pub roughness: f32,
    pub uv_scale: f32,
    pub alpha_cutoff: f32,
    /// Optional custom `RGBA8` texture index returned by [`EngineAssetStore::register_rgba8_texture`].
    pub albedo_texture: Option<u32>,
}

impl Default for RuntimeMaterialDesc {
    fn default() -> Self {
        Self {
            base_color: [0.88, 0.85, 0.80, 1.0],
            emissive: [0.0, 0.0, 0.0],
            metallic: 0.05,
            roughness: 0.65,
            uv_scale: 1.0,
            alpha_cutoff: 0.0,
            albedo_texture: None,
        }
    }
}

/// Decoded `RGBA8` texture retained in [`EngineAssetStore`] for automatic GPU PBR atlas packing.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RuntimeTextureAsset {
    pub width: u32,
    pub height: u32,
    pub rgba8: Vec<u8>,
}

/// Retains runtime meshes, PBR materials, and decoded `RGBA8` textures registered via `EngineContext`
/// so `Engine::run_windowed` uploads and renders real game geometry & textures automatically.
#[derive(Clone, Debug)]
pub struct EngineAssetStore {
    meshes: BTreeMap<u32, RuntimeMeshAsset>,
    materials: Vec<RuntimeMaterialDesc>,
    textures: Vec<RuntimeTextureAsset>,
    dirty_deformable_meshes: Vec<u32>,
    topology_generation: u64,
}

impl Default for EngineAssetStore {
    fn default() -> Self {
        let mut meshes = BTreeMap::new();
        let cube = RuntimeMeshAsset::unit_cube();
        meshes.insert(0, cube.clone());
        meshes.insert(1, cube);
        let materials = vec![
            RuntimeMaterialDesc::default(),
            RuntimeMaterialDesc {
                base_color: [0.95, 0.78, 0.35, 1.0],
                emissive: [0.04, 0.02, 0.0],
                metallic: 0.80,
                roughness: 0.28,
                uv_scale: 1.0,
                alpha_cutoff: 0.0,
                albedo_texture: None,
            },
        ];
        Self {
            meshes,
            materials,
            textures: Vec::new(),
            dirty_deformable_meshes: Vec::new(),
            topology_generation: 1,
        }
    }
}

impl EngineAssetStore {
    #[must_use]
    pub const fn topology_generation(&self) -> u64 {
        self.topology_generation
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
    pub fn meshes(&self) -> &BTreeMap<u32, RuntimeMeshAsset> {
        &self.meshes
    }

    #[must_use]
    pub fn materials(&self) -> &[RuntimeMaterialDesc] {
        &self.materials
    }

    #[must_use]
    pub fn textures(&self) -> &[RuntimeTextureAsset] {
        &self.textures
    }

    /// Inserts or replaces a mesh under `mesh_asset_id` (`Renderable::meshlet_asset_id`).
    pub fn insert_mesh(&mut self, mesh_asset_id: u32, mesh: RuntimeMeshAsset) {
        self.meshes.insert(mesh_asset_id, mesh);
        self.topology_generation = self.topology_generation.wrapping_add(1);
    }

    /// Allocates the next unused `mesh_asset_id`, inserts `mesh`, and returns the new ID.
    pub fn register_mesh(&mut self, mesh: RuntimeMeshAsset) -> u32 {
        let next_id = self.meshes.keys().next_back().map_or(2, |&k| k + 1);
        self.insert_mesh(next_id, mesh);
        next_id
    }

    /// Updates vertex positions and normals of a deformable `RuntimeMeshAsset` in place so the GPU
    /// executes a fast `VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR` `BLAS` refit (`REN-H05`).
    pub fn update_deformable_mesh(
        &mut self,
        mesh_asset_id: u32,
        new_positions: Vec<[f32; 3]>,
        new_normals: Vec<[f32; 3]>,
    ) -> bool {
        let Some(entry) = self.meshes.get_mut(&mesh_asset_id) else {
            return false;
        };
        if !entry.deformable || entry.positions.len() != new_positions.len() {
            return false;
        }
        entry.positions = new_positions;
        entry.normals = new_normals;
        if !self.dirty_deformable_meshes.contains(&mesh_asset_id) {
            self.dirty_deformable_meshes.push(mesh_asset_id);
        }
        true
    }

    #[cfg(all(feature = "backend-vulkan", feature = "shaders", target_os = "windows"))]
    pub(crate) fn take_dirty_deformable_meshes(&mut self) -> Vec<u32> {
        std::mem::take(&mut self.dirty_deformable_meshes)
    }

    /// Registers a decoded `RGBA8` texture and returns its texture slot for [`RuntimeMaterialDesc`].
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

    /// Registers a PBR material and returns its `material_slot` (`Renderable::material_slot`).
    pub fn register_material(&mut self, mat: RuntimeMaterialDesc) -> u32 {
        let slot = self.materials.len() as u32;
        self.materials.push(mat);
        self.topology_generation = self.topology_generation.wrapping_add(1);
        slot
    }
}

#[cfg(all(feature = "backend-vulkan", feature = "shaders", target_os = "windows"))]
pub(crate) struct WindowedPersistentGpuCache {
    rt_spirv: Option<Vec<u8>>,
    post_spirv: Option<Vec<u8>>,
    pub(crate) ui_msdf_spirv: Option<Vec<u8>>,
    scene: Option<monorok_rhi_vk::VulkanPersistentRtScene>,
    mesh_id_to_slot: BTreeMap<u32, u32>,
    built_generation: u64,
    built_extent: (u32, u32),
}

#[cfg(all(feature = "backend-vulkan", feature = "shaders", target_os = "windows"))]
impl WindowedPersistentGpuCache {
    pub(crate) fn initialize(vk_gpu: &monorok_rhi_vk::Vulkan13Device) -> Self {
        let mut sc = monorok_shader::SlangCompiler::discover();
        let shaders_dir = crate::engine_shaders_dir();
        let has_rt = monorok_rhi::GraphicsDevice::capabilities(vk_gpu).hardware_ray_tracing;

        let (rt_spirv, post_spirv) = if has_rt && sc.is_available() {
            let chain_path = shaders_dir.join("solari_pbr_post_chain.slang");
            if chain_path.is_file() {
                let p1 = sc
                    .compile_file(
                        &chain_path,
                        Some(&shaders_dir),
                        "csSolariPersistentPbrRt",
                        monorok_shader::ShaderStage::Compute,
                        monorok_shader::ShaderTarget::Spirv1_5,
                    )
                    .ok()
                    .map(|c| c.bytecode);
                let p2 = sc
                    .compile_file(
                        &chain_path,
                        Some(&shaders_dir),
                        "csChainedSvgfAndAgxPost",
                        monorok_shader::ShaderStage::Compute,
                        monorok_shader::ShaderTarget::Spirv1_5,
                    )
                    .ok()
                    .map(|c| c.bytecode);
                (p1, p2)
            } else {
                (None, None)
            }
        } else {
            (None, None)
        };

        let ui_msdf_spirv = if vk_gpu.is_hardware_backed() && sc.is_available() {
            let ui_path = shaders_dir.join("ui_msdf_composite.slang");
            if ui_path.is_file() {
                sc.compile_file(
                    &ui_path,
                    Some(&shaders_dir),
                    "csCompositeUiAndMsdf",
                    monorok_shader::ShaderStage::Compute,
                    monorok_shader::ShaderTarget::Spirv1_5,
                )
                .ok()
                .map(|c| c.bytecode)
            } else {
                None
            }
        } else {
            None
        };

        Self {
            rt_spirv,
            post_spirv,
            ui_msdf_spirv,
            scene: None,
            mesh_id_to_slot: BTreeMap::new(),
            built_generation: 0,
            built_extent: (0, 0),
        }
    }

    #[allow(clippy::too_many_lines)]
    pub(crate) fn render_world_persistent_rt(
        &mut self,
        vk_gpu: &mut monorok_rhi_vk::Vulkan13Device,
        store: &mut EngineAssetStore,
        world: &monorok_ecs::World,
        env: &crate::SceneEnvironment,
        width: u32,
        height: u32,
    ) -> Option<Vec<u8>> {
        let (Some(rt_spv), Some(post_spv)) = (self.rt_spirv.as_deref(), self.post_spirv.as_deref())
        else {
            return None;
        };

        if self.scene.is_none()
            || self.built_generation != store.topology_generation()
            || self.built_extent != (width, height)
        {
            let mut packer = monorok_rhi_vk::PbrAtlasPacker::new_with_defaults();
            let mut tex_slot_to_tile = Vec::with_capacity(store.textures().len());
            for tex in store.textures() {
                tex_slot_to_tile.push(packer.add_rgba8_texture(tex.width, tex.height, &tex.rgba8));
            }
            let (atlas_w, atlas_h, atlas_rgba8) = packer.build_atlas_rgba8();

            let mut gpu_meshes = Vec::with_capacity(store.meshes().len());
            let mut deform_flags = Vec::with_capacity(store.meshes().len());
            let mut id_map = BTreeMap::new();
            for (&mesh_id, m) in store.meshes() {
                let slot = gpu_meshes.len() as u32;
                id_map.insert(mesh_id, slot);
                gpu_meshes.push(monorok_rhi_vk::GpuRtMeshAsset {
                    positions: m.positions.clone(),
                    normals: m.normals.clone(),
                    uvs: m.uvs.clone(),
                    indices: m.indices.clone(),
                });
                deform_flags.push(m.deformable);
            }

            let gpu_mats: Vec<monorok_rhi_vk::GpuRtTexturedMaterial> = store
                .materials()
                .iter()
                .enumerate()
                .map(|(idx, mat)| {
                    let albedo_tile = mat
                        .albedo_texture
                        .and_then(|ts| tex_slot_to_tile.get(ts as usize).copied())
                        .unwrap_or(if idx == 0 {
                            0
                        } else {
                            monorok_rhi_vk::PbrAtlasPacker::TILE_WHITE_ALBEDO
                        });
                    let normal_tile = if mat.albedo_texture.is_none() && idx == 0 {
                        1
                    } else {
                        monorok_rhi_vk::PbrAtlasPacker::TILE_FLAT_NORMAL
                    };
                    monorok_rhi_vk::GpuRtTexturedMaterial {
                        base_color: mat.base_color,
                        emissive: mat.emissive,
                        metallic: mat.metallic,
                        roughness: mat.roughness,
                        uv_scale: mat.uv_scale,
                        albedo_tile,
                        normal_tile,
                        mr_tile: monorok_rhi_vk::PbrAtlasPacker::TILE_NEUTRAL_MR,
                        alpha_cutoff: mat.alpha_cutoff,
                        pad0: [0; 2],
                    }
                })
                .collect();

            self.scene = vk_gpu
                .create_persistent_rt_scene(
                    rt_spv,
                    "csSolariPersistentPbrRt",
                    post_spv,
                    "csChainedSvgfAndAgxPost",
                    width,
                    height,
                    &gpu_meshes,
                    &deform_flags,
                    &gpu_mats,
                    atlas_w,
                    atlas_h,
                    &atlas_rgba8,
                )
                .ok();
            self.mesh_id_to_slot = id_map;
            self.built_generation = store.topology_generation();
            self.built_extent = (width, height);
            let _ = store.take_dirty_deformable_meshes();
        }

        let scene = self.scene.as_mut()?;
        for dirty_id in store.take_dirty_deformable_meshes() {
            if let (Some(&slot), Some(m)) = (
                self.mesh_id_to_slot.get(&dirty_id),
                store.meshes().get(&dirty_id),
            ) {
                let _ = scene.refit_deformable_blas(slot as usize, &m.positions, &m.normals);
            }
        }

        let max_mat = (store.material_count().saturating_sub(1)) as u32;
        let mut instances = Vec::new();
        for (e, r) in world.renderables.iter() {
            if r.visible && !r.culled {
                if let Some(tr) = world.transforms.get(e) {
                    let m = tr.to_matrix();
                    let mesh_slot = self
                        .mesh_id_to_slot
                        .get(&r.meshlet_asset_id)
                        .copied()
                        .unwrap_or(0);
                    instances.push(monorok_rhi_vk::GpuRtMeshInstance {
                        mesh_index: mesh_slot,
                        material_index: r.material_slot.min(max_mat),
                        custom_id: e.index.saturating_add(1),
                        transform_3x4: [
                            [m.cols[0][0], m.cols[1][0], m.cols[2][0], m.cols[3][0]],
                            [m.cols[0][1], m.cols[1][1], m.cols[2][1], m.cols[3][1]],
                            [m.cols[0][2], m.cols[1][2], m.cols[2][2], m.cols[3][2]],
                        ],
                    });
                }
            }
        }
        if instances.is_empty() {
            return None;
        }

        let fwd = (env.camera_target - env.camera_eye).normalize_or_zero();
        let right = fwd.cross(monorok_core::Vec3::Y).normalize_or_zero();
        let up = right.cross(fwd).normalize_or_zero();
        let to_sun = (-env.sun_direction).normalize_or_zero();
        let gpu_view = monorok_rhi_vk::GpuFullscreenRtView {
            width,
            height,
            selected_custom_index: 0,
            fov_tan_half: (60.0_f32.to_radians() * 0.5).tan(),
            camera_eye: [env.camera_eye.x, env.camera_eye.y, env.camera_eye.z],
            aspect: (width as f32) / (height.max(1) as f32),
            camera_forward: [fwd.x, fwd.y, fwd.z],
            pad0: 0.0,
            camera_right: [right.x, right.y, right.z],
            pad1: 0.0,
            camera_up: [up.x, up.y, up.z],
            pad2: 0.0,
            to_sun: [to_sun.x, to_sun.y, to_sun.z],
            pad3: 0.0,
        };
        scene.render_chained_frame(&gpu_view, &instances).ok()
    }
}
