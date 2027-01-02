#![forbid(unsafe_code)]
//! `monorok-scene`: Level streaming lifecycle (load, unload, switch), prefab instantiation,
//! persistent [`StableId`] object references (`HND-004`), and hierarchical scene graphs with
//! full 3D TRS (`position + rotation + scale`) breadth-first world-transform propagation.

pub mod asset_store;
pub mod cryogenic_glazing;
pub mod geomorphic_erosion;
pub mod landmark_save;
pub mod metric_portals;
pub mod phototropic_biome;
pub mod pluvial_hydrology;
pub mod serialization;
pub mod speculative_streamer;
pub mod streaming;
pub mod turing_morphogenesis;
pub mod weather_front;

pub use cryogenic_glazing::{
    CryogenicSurfaceGlazing, CryogenicSurfaceState, SubstrateThermalBacking,
};
pub use geomorphic_erosion::{ErosionStepReport, GeomorphicErosionField};
pub use landmark_save::{
    CausalSaveFact, LandmarkRestoreReport, LandmarkSaveJournal, SaveJournalError, MRKSAVE_MAGIC,
    MRKSAVE_VERSION,
};
pub use metric_portals::{
    ConformalPortalLink, MetricPortalManifold, PortalAperture, PortalRaySegment,
    PortalTraversalState,
};
pub use phototropic_biome::{BiomePatch, BiomeStepReport, PhototropicBiomeField};
pub use pluvial_hydrology::{CanopyOccluderAabb, PluvialCanopyHydrology, WetSurfaceAppearance};
pub use speculative_streamer::{
    PlayerIntentBranch, PredictedSectorPrefetch, PredictedVsmPagePrefetch, SpeculativePrefetchPlan,
    SpeculativeSectorStreamer,
};
pub use turing_morphogenesis::{TuringMorphogenesisShader, TuringPatternPreset};
pub use weather_front::{
    PrecipitationPhase, SynopticFrontTarget, SynopticWeatherFrontContinuum, WeatherContinuumReport,
};

#[cfg(feature = "animation")]
pub use asset_store::RuntimeSkinnedRig;
pub use asset_store::{
    AnomalyGustCenter, CustomGpuComputePassDesc, DirectGpuInstanceDesc, EngineAssetStore,
    FoliageWindMeshStream, GpuSkinStreamData, MeshLodStep, OverlayLayerDesc,
    RuntimeFoliageLayerDesc, RuntimeMaterialDesc, RuntimeMeshAsset, RuntimeTerrainDesc,
    RuntimeTextureAsset, RuntimeVfxEmitterDesc, SceneEnvironment, SurfaceInteractionStamp,
};
pub use monorok_core::{CompressedTextureAsset, CompressedTextureFormat, CompressedTextureMip};
pub use monorok_rhi::{
    evaluate_wave_probe_cpu, GpuDecalCmd, GpuFogVolume, GpuVfxEmitterCmd, GpuVsmCascadeDesc,
    GpuWaveProbeQuery, GpuWaveProbeResult, GpuXrayParticleCollisionTables, GpuXrayParticleDispatch,
    GpuXrayParticlePoolClear, GpuXrayParticleQuadSpan, GpuXrayParticleStaticTables,
    GPU_VFX_POOL_CAPACITY, MAX_GPU_DECALS, MAX_GPU_FOG_VOLUMES, MAX_GPU_VFX_EMITTERS,
    VSM_CLIPMAP_CASCADES, VSM_MAX_PHYSICAL_PAGES, VSM_PAGE_GRID_DIM, VSM_PHYSICAL_PAGE_PX,
};

/// Packs a simulator [`monorok_sim::ParticleBurst`] into the renderer's emitter upload.
#[must_use]
pub const fn particle_burst_to_gpu(burst: &monorok_sim::ParticleBurst) -> GpuVfxEmitterCmd {
    let origin = burst.origin;
    let direction = burst.direction;
    let gravity = burst.gravity;
    GpuVfxEmitterCmd {
        origin_spread: [origin.x, origin.y, origin.z, burst.spread_rad],
        dir_speed_min: [direction.x, direction.y, direction.z, burst.speed_min],
        gravity_speed_max: [gravity.x, gravity.y, gravity.z, burst.speed_max],
        physics_params: [
            burst.drag,
            burst.curl_strength,
            burst.curl_frequency,
            burst.restitution,
        ],
        life_size_floor: [
            burst.lifetime_sec,
            burst.start_size,
            burst.end_size,
            burst.floor_y,
        ],
        tint_rgba: burst.tint_rgba,
        pool_range: [burst.pool_first, burst.pool_capacity, 0, burst.spawn_count],
        stretch_seed_blend: [
            burst.velocity_stretch.to_bits(),
            burst.seed,
            burst.blend_mode,
            burst.flags,
        ],
    }
}
pub use serialization::{
    decode_scene_binary_payload, deserialize_scene_from_mrks, encode_scene_binary_payload,
    instantiate_prefab_with_overrides, serialize_scene_to_mrks, PrefabPropertyOverride,
    SaveGameData, SaveMigrationRegistry,
};
#[cfg(feature = "streaming-pack")]
pub use streaming::{
    decode_sector_mesh_blob, encode_sector_mesh_blob, AsyncWorldStreamingPipeline,
    PendingSectorUpload,
};
pub use streaming::{SectorCoord, SectorResidency, SectorStreamEvent, WorldSectorStreamer};

use std::error::Error;
use std::fmt;

use monorok_core::{StableId, Vec3};
use monorok_ecs::{Entity, Transform, World};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SceneId(pub u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SceneStatus {
    Unloaded,
    Loaded,
    Active,
}

/// Actionable scene & hierarchy error (`GEN-010`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SceneError {
    SceneNotFound(SceneId),
    CannotUnloadActiveScene(SceneId),
    NodeNotFound(u32),
    CannotModifyRootHierarchy,
    CyclicHierarchyDetected {
        node_id: u32,
        target_parent_id: u32,
    },
    /// Prefab node `node_index` named a parent that is not an earlier node.
    InvalidPrefabParent {
        parent_index: usize,
        node_index: usize,
    },
    /// `.mrks` `node {id}` was a duplicate, a hole, or a forward reference.
    InvalidSceneNodeId {
        id: u32,
        expected: u32,
    },
}

impl fmt::Display for SceneError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::SceneNotFound(id) => write!(
                f,
                "scene {id:?} is not registered in SceneManager; call register_scene() first"
            ),
            Self::CannotUnloadActiveScene(id) => write!(
                f,
                "cannot unload active scene {id:?}; switch to another scene before unloading"
            ),
            Self::NodeNotFound(node_id) => write!(
                f,
                "scene node {node_id} does not exist or has been removed from this scene"
            ),
            Self::CannotModifyRootHierarchy => write!(
                f,
                "cannot reparent or delete WorldRoot (node 0); modify child nodes instead"
            ),
            Self::CyclicHierarchyDetected {
                node_id,
                target_parent_id,
            } => write!(
                f,
                "cannot reparent node {node_id} under {target_parent_id}: would create a transform cycle"
            ),
            Self::InvalidPrefabParent {
                parent_index,
                node_index,
            } => write!(
                f,
                "prefab node {node_index} references parent index {parent_index}, which is not an earlier node"
            ),
            Self::InvalidSceneNodeId { id, expected } => write!(
                f,
                "scene file node id {id} is not the next id {expected}; forward references and duplicates are rejected"
            ),
        }
    }
}

impl Error for SceneError {}

#[derive(Clone, Debug)]
pub struct SceneNode {
    pub id: u32,
    pub stable_id: StableId,
    pub name: String,
    pub entity: Option<Entity>,
    pub parent: Option<u32>,
    pub children: Vec<u32>,
    pub local_transform: Transform,
    pub world_transform: Transform,
    pub active: bool,
}

/// Reusable hierarchical template that can be stamped into any [`Scene`] (`SER-*` prefab model).
#[derive(Clone, Debug)]
pub struct PrefabNodeDesc {
    pub name: String,
    pub parent_index: Option<usize>,
    pub local_transform: Transform,
}

#[derive(Clone, Debug)]
pub struct Prefab {
    pub stable_id: StableId,
    pub name: String,
    pub nodes: Vec<PrefabNodeDesc>,
}

impl Prefab {
    #[must_use]
    pub fn new(name: impl Into<String>, root_local: Transform) -> Self {
        let prefab_name = name.into();
        let stable_id = StableId::from_path(&format!("prefab:{prefab_name}"));
        Self {
            stable_id,
            nodes: vec![PrefabNodeDesc {
                name: prefab_name.clone(),
                parent_index: None,
                local_transform: root_local,
            }],
            name: prefab_name,
        }
    }

    /// # Errors
    /// Returns [`SceneError::InvalidPrefabParent`] when `parent_index` is not an earlier node.
    pub fn add_child(
        &mut self,
        parent_index: usize,
        name: impl Into<String>,
        local_transform: Transform,
    ) -> Result<usize, SceneError> {
        let idx = self.nodes.len();
        if parent_index >= idx {
            return Err(SceneError::InvalidPrefabParent {
                parent_index,
                node_index: idx,
            });
        }
        self.nodes.push(PrefabNodeDesc {
            name: name.into(),
            parent_index: Some(parent_index),
            local_transform,
        });
        Ok(idx)
    }
}

#[derive(Clone, Debug)]
pub struct Scene {
    pub id: SceneId,
    pub stable_id: StableId,
    pub name: String,
    pub asset_pack: String,
    pub status: SceneStatus,
    nodes: Vec<SceneNode>,
    bfs_scratch: Vec<u32>,
    /// While non-zero, hierarchy edits skip [`Self::propagate_transforms`] until the bulk edit ends.
    propagate_defer: u32,
}

impl Scene {
    #[must_use]
    pub fn new(id: SceneId, name: impl Into<String>, asset_pack: impl Into<String>) -> Self {
        let scene_name = name.into();
        let pack = asset_pack.into();
        let stable_id = StableId::from_path(&pack);
        let root = SceneNode {
            id: 0,
            stable_id: StableId::from_path(&format!("{pack}#WorldRoot")),
            name: "WorldRoot".to_string(),
            entity: None,
            parent: None,
            children: Vec::new(),
            local_transform: Transform::IDENTITY,
            world_transform: Transform::IDENTITY,
            active: true,
        };
        Self {
            id,
            stable_id,
            name: scene_name,
            asset_pack: pack,
            status: SceneStatus::Unloaded,
            nodes: vec![root],
            bfs_scratch: Vec::with_capacity(32),
            propagate_defer: 0,
        }
    }

    /// Defers world-transform propagation so a load can dirty the hierarchy once.
    pub fn begin_deferred_propagation(&mut self) {
        self.propagate_defer = self.propagate_defer.saturating_add(1);
    }

    /// Ends one deferred batch and propagates when the outermost batch finishes.
    pub fn end_deferred_propagation(&mut self, world: Option<&mut World>) {
        self.propagate_defer = self.propagate_defer.saturating_sub(1);
        if self.propagate_defer == 0 {
            self.propagate_transforms(world);
        }
    }

    fn note_hierarchy_edit(&mut self) {
        if self.propagate_defer == 0 {
            self.propagate_transforms(None);
        }
    }

    #[must_use]
    pub fn nodes(&self) -> &[SceneNode] {
        &self.nodes
    }

    /// Adds a child node under `parent_id` and cascades full 3D world transforms.
    ///
    /// # Errors
    /// Returns [`SceneError::NodeNotFound`] if `parent_id` is out of bounds.
    pub fn add_child_node(
        &mut self,
        parent_id: u32,
        name: impl Into<String>,
        local_transform: Transform,
        entity: Option<Entity>,
    ) -> Result<u32, SceneError> {
        if parent_id as usize >= self.nodes.len() {
            return Err(SceneError::NodeNotFound(parent_id));
        }
        let child_id = self.nodes.len() as u32;
        let child_name = name.into();
        let stable_id =
            StableId::from_path(&format!("{}#node:{child_id}:{child_name}", self.asset_pack));
        self.nodes.push(SceneNode {
            id: child_id,
            stable_id,
            name: child_name,
            entity,
            parent: Some(parent_id),
            children: Vec::new(),
            local_transform,
            world_transform: local_transform,
            active: true,
        });
        self.nodes[parent_id as usize].children.push(child_id);
        self.note_hierarchy_edit();
        Ok(child_id)
    }

    /// Instantiates a [`Prefab`] subtree under `parent_id` with an instance root offset.
    ///
    /// # Errors
    /// Returns [`SceneError::NodeNotFound`] if `parent_id` does not exist.
    pub fn instantiate_prefab(
        &mut self,
        parent_id: u32,
        prefab: &Prefab,
        instance_offset: Transform,
        mut world: Option<&mut World>,
    ) -> Result<Vec<u32>, SceneError> {
        if parent_id as usize >= self.nodes.len() {
            return Err(SceneError::NodeNotFound(parent_id));
        }
        self.begin_deferred_propagation();
        let mut created_ids = Vec::with_capacity(prefab.nodes.len());
        let mut failed: Option<SceneError> = None;
        for (idx, desc) in prefab.nodes.iter().enumerate() {
            let attach_parent = match desc.parent_index {
                None => parent_id,
                Some(p_idx) => match created_ids.get(p_idx).copied() {
                    Some(id) if p_idx < idx => id,
                    _ => {
                        failed = Some(SceneError::InvalidPrefabParent {
                            parent_index: p_idx,
                            node_index: idx,
                        });
                        break;
                    }
                },
            };
            let local = if idx == 0 {
                instance_offset.mul_transform(&desc.local_transform)
            } else {
                desc.local_transform
            };
            let entity = world.as_deref_mut().map(World::spawn);
            match self.add_child_node(attach_parent, desc.name.clone(), local, entity) {
                Ok(node_id) => created_ids.push(node_id),
                Err(err) => {
                    failed = Some(err);
                    break;
                }
            }
        }
        self.end_deferred_propagation(world);
        if let Some(err) = failed {
            return Err(err);
        }
        Ok(created_ids)
    }

    #[must_use]
    pub fn is_descendant_of(&self, candidate_id: u32, ancestor_id: u32) -> bool {
        let mut cursor = self.nodes.get(candidate_id as usize).and_then(|n| n.parent);
        while let Some(pid) = cursor {
            if pid == ancestor_id {
                return true;
            }
            cursor = self.nodes.get(pid as usize).and_then(|n| n.parent);
        }
        false
    }

    /// Moves `node_id` under `new_parent_id`, rejecting root mutations and hierarchy cycles.
    ///
    /// # Errors
    /// Returns [`SceneError`] if `node_id == 0`, either node does not exist, or a cycle would form.
    pub fn reparent_node(&mut self, node_id: u32, new_parent_id: u32) -> Result<(), SceneError> {
        if node_id == 0 {
            return Err(SceneError::CannotModifyRootHierarchy);
        }
        if node_id as usize >= self.nodes.len() {
            return Err(SceneError::NodeNotFound(node_id));
        }
        if new_parent_id as usize >= self.nodes.len() {
            return Err(SceneError::NodeNotFound(new_parent_id));
        }
        if node_id == new_parent_id || self.is_descendant_of(new_parent_id, node_id) {
            return Err(SceneError::CyclicHierarchyDetected {
                node_id,
                target_parent_id: new_parent_id,
            });
        }

        if let Some(old_parent) = self.nodes[node_id as usize].parent {
            self.nodes[old_parent as usize]
                .children
                .retain(|&cid| cid != node_id);
        }
        self.nodes[node_id as usize].parent = Some(new_parent_id);
        self.nodes[new_parent_id as usize].children.push(node_id);
        self.note_hierarchy_edit();
        Ok(())
    }

    /// Toggles `node_id`'s active state and updates propagated world transforms.
    ///
    /// # Errors
    /// Returns [`SceneError::NodeNotFound`] if `node_id` is invalid.
    pub fn set_node_active(&mut self, node_id: u32, active: bool) -> Result<(), SceneError> {
        let node = self
            .nodes
            .get_mut(node_id as usize)
            .ok_or(SceneError::NodeNotFound(node_id))?;
        node.active = active;
        self.note_hierarchy_edit();
        Ok(())
    }

    /// Translates `node_id`'s local transform by `delta` and cascades to all descendants.
    ///
    /// # Errors
    /// Returns [`SceneError::NodeNotFound`] if `node_id` is invalid.
    pub fn translate_local(&mut self, node_id: u32, delta: Vec3) -> Result<(), SceneError> {
        let node = self
            .nodes
            .get_mut(node_id as usize)
            .ok_or(SceneError::NodeNotFound(node_id))?;
        node.local_transform.position += delta;
        self.note_hierarchy_edit();
        Ok(())
    }

    /// Replaces `node_id`'s full 3D `local_transform` (`position`, `rotation`, `scale`) and cascades
    /// world transforms (`TOOL-003`).
    ///
    /// # Errors
    /// Returns [`SceneError::NodeNotFound`] if `node_id` is invalid.
    pub fn set_local_transform(
        &mut self,
        node_id: u32,
        local_transform: Transform,
    ) -> Result<(), SceneError> {
        let node = self
            .nodes
            .get_mut(node_id as usize)
            .ok_or(SceneError::NodeNotFound(node_id))?;
        node.local_transform = local_transform;
        self.note_hierarchy_edit();
        Ok(())
    }

    /// Deterministic zero-allocation breadth-first TRS transform cascade from `WorldRoot`,
    /// optionally writing resolved world transforms into `monorok-ecs::World`.
    pub fn propagate_transforms(&mut self, mut ecs_world: Option<&mut World>) {
        self.bfs_scratch.clear();
        self.bfs_scratch.push(0);
        self.nodes[0].world_transform = self.nodes[0].local_transform;

        let mut head = 0;
        while head < self.bfs_scratch.len() {
            let current_id = self.bfs_scratch[head] as usize;
            head += 1;

            let parent_world = self.nodes[current_id].world_transform;
            let parent_active = self.nodes[current_id].active;
            let child_count = self.nodes[current_id].children.len();

            for c_idx in 0..child_count {
                let child_id = self.nodes[current_id].children[c_idx];
                let child = &mut self.nodes[child_id as usize];
                let resolved = parent_world.mul_transform(&child.local_transform);
                child.world_transform = resolved;
                if parent_active && child.active {
                    if let (Some(world), Some(entity)) = (ecs_world.as_deref_mut(), child.entity) {
                        world
                            .transforms
                            .insert_tracked(entity, resolved, world.tick);
                    }
                }
                self.bfs_scratch.push(child_id);
            }
        }
    }
}

/// Manages scene streaming states and active level switching.
#[derive(Clone, Debug, Default)]
pub struct SceneManager {
    scenes: Vec<Scene>,
    active_scene: Option<SceneId>,
}

impl SceneManager {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            scenes: Vec::new(),
            active_scene: None,
        }
    }

    pub fn register_scene(&mut self, scene: Scene) {
        self.scenes.push(scene);
    }

    #[must_use]
    pub const fn active_scene_id(&self) -> Option<SceneId> {
        self.active_scene
    }

    #[must_use]
    pub fn get_scene(&self, id: SceneId) -> Option<&Scene> {
        self.scenes.iter().find(|s| s.id == id)
    }

    #[must_use]
    pub fn get_scene_mut(&mut self, id: SceneId) -> Option<&mut Scene> {
        self.scenes.iter_mut().find(|s| s.id == id)
    }

    /// Marks an unloaded scene as resident in memory.
    ///
    /// # Errors
    /// Returns [`SceneError::SceneNotFound`] if `id` is unregistered.
    pub fn load_scene(&mut self, id: SceneId) -> Result<(), SceneError> {
        let scene = self
            .get_scene_mut(id)
            .ok_or(SceneError::SceneNotFound(id))?;
        if scene.status == SceneStatus::Unloaded {
            scene.status = SceneStatus::Loaded;
        }
        Ok(())
    }

    /// Unloads a non-active scene.
    ///
    /// # Errors
    /// Returns [`SceneError::CannotUnloadActiveScene`] if `id` is currently active.
    pub fn unload_scene(&mut self, id: SceneId) -> Result<(), SceneError> {
        if self.active_scene == Some(id) {
            return Err(SceneError::CannotUnloadActiveScene(id));
        }
        let scene = self
            .get_scene_mut(id)
            .ok_or(SceneError::SceneNotFound(id))?;
        scene.status = SceneStatus::Unloaded;
        Ok(())
    }

    /// Switches the active scene and flushes its resolved world transforms into `world`.
    ///
    /// # Errors
    /// Returns [`SceneError::SceneNotFound`] if `id` is unregistered.
    pub fn switch_scene(&mut self, id: SceneId, world: &mut World) -> Result<(), SceneError> {
        if !self.scenes.iter().any(|s| s.id == id) {
            return Err(SceneError::SceneNotFound(id));
        }
        for scene in &mut self.scenes {
            if scene.id == id {
                scene.status = SceneStatus::Active;
                scene.propagate_transforms(Some(world));
            } else if scene.status == SceneStatus::Active {
                scene.status = SceneStatus::Loaded;
            }
        }
        self.active_scene = Some(id);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::FRAC_PI_2;

    #[test]
    fn hierarchy_propagates_rotated_and_scaled_world_transforms_and_blocks_cycles() {
        let mut scene = Scene::new(SceneId(1), "Fjord Ruins", "levels/fjord.mrk");
        let group = scene
            .add_child_node(
                0,
                "RuinsGroup",
                Transform::from_xyz(10.0, 0.0, 0.0)
                    .with_rotation_y(FRAC_PI_2)
                    .with_uniform_scale(2.0),
                None,
            )
            .unwrap();
        // Local offset (0, 0, -5) rotated +90 deg around Y becomes (-5, 0, 0), scaled by 2 => (-10, 0, 0)
        // Plus parent world (10, 0, 0) => (0, 0, 0)!
        let obelisk = scene
            .add_child_node(group, "Obelisk", Transform::from_xyz(0.0, 0.0, -5.0), None)
            .unwrap();

        let pos = scene.nodes()[obelisk as usize].world_transform.position;
        assert!(pos.x.abs() < 1e-4 && pos.y.abs() < 1e-4 && pos.z.abs() < 1e-4);

        scene
            .translate_local(group, Vec3::new(5.0, 0.0, 0.0))
            .unwrap();
        let moved = scene.nodes()[obelisk as usize].world_transform.position;
        assert!((moved.x - 5.0).abs() < 1e-4);

        assert_eq!(
            scene.reparent_node(group, obelisk),
            Err(SceneError::CyclicHierarchyDetected {
                node_id: group,
                target_parent_id: obelisk,
            })
        );
    }

    #[test]
    fn prefab_instantiates_entities_and_hierarchy_into_scene() {
        let mut world = World::new();
        let mut scene = Scene::new(SceneId(2), "Citadel", "levels/citadel.mrk");

        let mut torch_prefab = Prefab::new("BrazierTorch", Transform::IDENTITY);
        torch_prefab
            .add_child(0, "FlameEmitter", Transform::from_xyz(0.0, 1.5, 0.0))
            .expect("prefab child");

        let ids = scene
            .instantiate_prefab(
                0,
                &torch_prefab,
                Transform::from_xyz(4.0, 0.0, -6.0),
                Some(&mut world),
            )
            .unwrap();
        assert_eq!(ids.len(), 2);
        assert_eq!(world.entity_count(), 2);

        let flame_world = scene.nodes()[ids[1] as usize].world_transform.position;
        assert_eq!(flame_world, Vec3::new(4.0, 1.5, -6.0));
    }

    #[test]
    fn mrks_text_roundtrip_and_save_schema_migration_preserve_scene_and_player_data() {
        let mut scene = Scene::new(SceneId(7), "Sanctuary", "scenes/sanctuary.mrk");
        scene
            .add_child_node(0, "Altar", Transform::from_xyz(3.0, 1.0, -9.0), None)
            .unwrap();
        let mrks = serialize_scene_to_mrks(&scene);
        let restored = deserialize_scene_from_mrks(&mrks).unwrap();
        assert_eq!(restored.name, "Sanctuary");
        assert_eq!(restored.nodes().len(), 2);
        assert!((restored.nodes()[1].local_transform.position.x - 3.0).abs() < 1e-3);

        let bin = encode_scene_binary_payload(&scene);
        let bin_restored = decode_scene_binary_payload(&bin).unwrap();
        assert_eq!(bin_restored.name, "Sanctuary");
        assert_eq!(bin_restored.nodes().len(), 2);

        let mut reg = SaveMigrationRegistry::new(3);
        reg.register_step(1, |map| {
            if let Some(gold) = map.remove("coins") {
                map.insert("crowns".to_string(), gold);
            }
        });
        reg.register_step(2, |map| {
            map.entry("stamina_max".to_string())
                .or_insert_with(|| "100".to_string());
        });

        let mut save = SaveGameData {
            schema_version: 1,
            entries: [("coins".to_string(), "250".to_string())]
                .into_iter()
                .collect(),
        };
        assert!(reg.upgrade_to_current(&mut save));
        assert_eq!(save.schema_version, 3);
        assert_eq!(save.entries.get("crowns").map(String::as_str), Some("250"));
        assert_eq!(
            save.entries.get("stamina_max").map(String::as_str),
            Some("100")
        );
    }

    #[test]
    fn instantiate_prefab_rejects_a_forward_parent_index() {
        let mut scene = Scene::new(SceneId(1), "Yard", "scenes/yard.mrk");
        let mut prefab = Prefab::new("Broken", Transform::IDENTITY);
        prefab.nodes.push(crate::PrefabNodeDesc {
            name: "Orphan".into(),
            parent_index: Some(5),
            local_transform: Transform::IDENTITY,
        });
        let err = scene
            .instantiate_prefab(0, &prefab, Transform::IDENTITY, None)
            .expect_err("forward parent");
        assert!(matches!(
            err,
            SceneError::InvalidPrefabParent {
                parent_index: 5,
                node_index: 1
            }
        ));
        assert!(prefab.add_child(9, "Nope", Transform::IDENTITY).is_err());
    }

    #[test]
    fn hires_textures_sky_cubemaps_and_gpu_skin_streams_track_dirty_state() {
        let mut store = EngineAssetStore::default();
        let gen0 = store.topology_generation();
        let tex_id = store.register_hires_3d_rgba8_texture(4, 4, vec![255; 64]);
        assert_eq!(
            tex_id & EngineAssetStore::HIRES_3D_TEXTURE_ID_FLAG,
            EngineAssetStore::HIRES_3D_TEXTURE_ID_FLAG
        );
        assert_eq!(store.topology_generation(), gen0);
        assert!(store.update_hires_3d_rgba8_texture(tex_id, 4, 4, vec![128; 64]));
        let mut dirty_hi = Vec::new();
        store.drain_dirty_hires_3d_textures_into(&mut dirty_hi);
        assert_eq!(dirty_hi, vec![0]);

        assert!(store.set_sky_cubemap_strip(0, 24, 4, vec![200; 24 * 4 * 4]));
        assert!(store.take_sky_cubemap_dirty(0));
        assert!(!store.take_sky_cubemap_dirty(0));
        assert!(store.set_sky_clouds_rgba8(8, 8, vec![180; 8 * 8 * 4]));
        assert!(store.take_sky_clouds_dirty());

        let mesh_id = store.register_mesh(RuntimeMeshAsset {
            positions: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            normals: vec![[0.0, 0.0, 1.0]; 3],
            uvs: vec![[0.0, 0.0]; 3],
            indices: vec![0, 1, 2],
            deformable: true,
        });
        assert!(store.register_gpu_skin_stream(
            mesh_id,
            vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            vec![[0.0, 0.0, 1.0]; 3],
            vec![[0.0, 0.0]; 3],
            vec![[0, 0, 0, 0]; 3],
            vec![[1.0, 0.0, 0.0, 0.0]; 3],
        ));
        let ident = [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
        assert!(store.update_gpu_skin_bones(mesh_id, &[ident], &[ident]));
        assert_eq!(store.take_dirty_deformable_meshes(), vec![mesh_id]);
    }

    #[test]
    fn particle_burst_packs_into_the_gpu_emitter_layout() {
        let burst = monorok_sim::ParticleBurst {
            origin: monorok_core::Vec3::new(1.0, 2.0, 3.0),
            spread_rad: 0.4,
            direction: monorok_core::Vec3::Y,
            speed_min: 1.5,
            gravity: monorok_core::Vec3::new(0.0, -9.81, 0.0),
            speed_max: 6.0,
            drag: 0.2,
            curl_strength: 0.3,
            curl_frequency: 0.4,
            restitution: 0.5,
            lifetime_sec: 0.8,
            start_size: 0.1,
            end_size: 0.02,
            floor_y: -1.0e9,
            tint_rgba: [1.7, 0.4, 0.1, 1.0],
            pool_first: 12,
            pool_capacity: 256,
            spawn_count: 9,
            velocity_stretch: 2.5,
            seed: 7,
            blend_mode: 1,
            flags: 1,
        };
        let cmd = particle_burst_to_gpu(&burst);
        assert_eq!(cmd.origin_spread, [1.0, 2.0, 3.0, 0.4]);
        assert_eq!(cmd.dir_speed_min[3], 1.5);
        assert_eq!(cmd.gravity_speed_max[1], -9.81);
        assert_eq!(cmd.physics_params, [0.2, 0.3, 0.4, 0.5]);
        assert_eq!(cmd.tint_rgba, [1.7, 0.4, 0.1, 1.0]);
        assert_eq!(cmd.pool_range, [12, 256, 0, 9]);
        assert_eq!(cmd.stretch_seed_blend[0], 2.5_f32.to_bits());
        assert_eq!(cmd.stretch_seed_blend[1], 7);
    }
}
