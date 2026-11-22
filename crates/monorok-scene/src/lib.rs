#![forbid(unsafe_code)]
//! `monorok-scene`: Level streaming lifecycle (load, unload, switch) and
//! hierarchical game-object scene graphs with deterministic world-transform propagation.

use monorok_core::Vec3;
use monorok_ecs::{Entity, Transform, World};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SceneId(pub u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SceneStatus {
    Unloaded,
    Loaded,
    Active,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SceneError {
    SceneNotFound,
    CannotUnloadActiveScene,
    NodeNotFound,
    CannotModifyRootHierarchy,
    CyclicHierarchyDetected,
}

#[derive(Clone, Debug)]
pub struct SceneNode {
    pub id: u32,
    pub name: String,
    pub entity: Option<Entity>,
    pub parent: Option<u32>,
    pub children: Vec<u32>,
    pub local_transform: Transform,
    pub world_transform: Transform,
    pub active: bool,
}

#[derive(Clone, Debug)]
pub struct Scene {
    pub id: SceneId,
    pub name: String,
    pub asset_pack: String,
    pub status: SceneStatus,
    nodes: Vec<SceneNode>,
}

impl Scene {
    pub fn new(id: SceneId, name: impl Into<String>, asset_pack: impl Into<String>) -> Self {
        let root = SceneNode {
            id: 0,
            name: "WorldRoot".to_string(),
            entity: None,
            parent: None,
            children: Vec::new(),
            local_transform: Transform::default(),
            world_transform: Transform::default(),
            active: true,
        };
        Self {
            id,
            name: name.into(),
            asset_pack: asset_pack.into(),
            status: SceneStatus::Unloaded,
            nodes: vec![root],
        }
    }

    pub fn nodes(&self) -> &[SceneNode] {
        &self.nodes
    }

    pub fn add_child_node(
        &mut self,
        parent_id: u32,
        name: impl Into<String>,
        local_transform: Transform,
        entity: Option<Entity>,
    ) -> Result<u32, SceneError> {
        if parent_id as usize >= self.nodes.len() {
            return Err(SceneError::NodeNotFound);
        }
        let child_id = self.nodes.len() as u32;
        self.nodes.push(SceneNode {
            id: child_id,
            name: name.into(),
            entity,
            parent: Some(parent_id),
            children: Vec::new(),
            local_transform,
            world_transform: local_transform,
            active: true,
        });
        self.nodes[parent_id as usize].children.push(child_id);
        self.propagate_transforms(None);
        Ok(child_id)
    }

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

    pub fn reparent_node(&mut self, node_id: u32, new_parent_id: u32) -> Result<(), SceneError> {
        if node_id == 0 {
            return Err(SceneError::CannotModifyRootHierarchy);
        }
        if node_id as usize >= self.nodes.len() || new_parent_id as usize >= self.nodes.len() {
            return Err(SceneError::NodeNotFound);
        }
        if node_id == new_parent_id || self.is_descendant_of(new_parent_id, node_id) {
            return Err(SceneError::CyclicHierarchyDetected);
        }

        if let Some(old_parent) = self.nodes[node_id as usize].parent {
            self.nodes[old_parent as usize]
                .children
                .retain(|&cid| cid != node_id);
        }
        self.nodes[node_id as usize].parent = Some(new_parent_id);
        self.nodes[new_parent_id as usize].children.push(node_id);
        self.propagate_transforms(None);
        Ok(())
    }

    pub fn translate_local(&mut self, node_id: u32, delta: Vec3) -> Result<(), SceneError> {
        let node = self
            .nodes
            .get_mut(node_id as usize)
            .ok_or(SceneError::NodeNotFound)?;
        node.local_transform.position = node.local_transform.position.add(delta);
        self.propagate_transforms(None);
        Ok(())
    }

    /// Deterministic breadth-first transform cascade from `WorldRoot` to all descendants,
    /// optionally writing resolved world transforms into `monorok-ecs::World`.
    pub fn propagate_transforms(&mut self, mut ecs_world: Option<&mut World>) {
        let mut queue = vec![0u32];
        self.nodes[0].world_transform = self.nodes[0].local_transform;

        let mut head = 0;
        while head < queue.len() {
            let current_id = queue[head];
            head += 1;

            let parent_world = self.nodes[current_id as usize].world_transform;
            let children = self.nodes[current_id as usize].children.clone();

            for child_id in children {
                let child = &mut self.nodes[child_id as usize];
                child.world_transform = Transform {
                    position: parent_world.position.add(child.local_transform.position),
                    rotation_y: parent_world.rotation_y + child.local_transform.rotation_y,
                    scale: parent_world.scale * child.local_transform.scale,
                };
                if let (Some(world), Some(entity)) = (ecs_world.as_deref_mut(), child.entity) {
                    world.transforms.insert(entity, child.world_transform);
                }
                queue.push(child_id);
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
    pub const fn new() -> Self {
        Self {
            scenes: Vec::new(),
            active_scene: None,
        }
    }

    pub fn register_scene(&mut self, scene: Scene) {
        self.scenes.push(scene);
    }

    pub fn active_scene_id(&self) -> Option<SceneId> {
        self.active_scene
    }

    pub fn get_scene(&self, id: SceneId) -> Option<&Scene> {
        self.scenes.iter().find(|s| s.id == id)
    }

    pub fn get_scene_mut(&mut self, id: SceneId) -> Option<&mut Scene> {
        self.scenes.iter_mut().find(|s| s.id == id)
    }

    pub fn load_scene(&mut self, id: SceneId) -> Result<(), SceneError> {
        let scene = self.get_scene_mut(id).ok_or(SceneError::SceneNotFound)?;
        if scene.status == SceneStatus::Unloaded {
            scene.status = SceneStatus::Loaded;
        }
        Ok(())
    }

    pub fn unload_scene(&mut self, id: SceneId) -> Result<(), SceneError> {
        if self.active_scene == Some(id) {
            return Err(SceneError::CannotUnloadActiveScene);
        }
        let scene = self.get_scene_mut(id).ok_or(SceneError::SceneNotFound)?;
        scene.status = SceneStatus::Unloaded;
        Ok(())
    }

    pub fn switch_scene(&mut self, id: SceneId, world: &mut World) -> Result<(), SceneError> {
        if !self.scenes.iter().any(|s| s.id == id) {
            return Err(SceneError::SceneNotFound);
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

    #[test]
    fn hierarchy_propagates_world_transforms_and_blocks_cycles() {
        let mut scene = Scene::new(SceneId(1), "Fjord Ruins", "levels/fjord.mrk");
        let group = scene
            .add_child_node(
                0,
                "RuinsGroup",
                Transform {
                    position: Vec3::new(10.0, 0.0, -20.0),
                    rotation_y: 0.0,
                    scale: 1.0,
                },
                None,
            )
            .unwrap();
        let obelisk = scene
            .add_child_node(
                group,
                "Obelisk",
                Transform {
                    position: Vec3::new(-3.0, 5.0, 2.0),
                    rotation_y: 0.0,
                    scale: 1.0,
                },
                None,
            )
            .unwrap();

        assert_eq!(
            scene.nodes()[obelisk as usize].world_transform.position,
            Vec3::new(7.0, 5.0, -18.0)
        );

        scene
            .translate_local(group, Vec3::new(5.0, 0.0, 0.0))
            .unwrap();
        assert_eq!(
            scene.nodes()[obelisk as usize].world_transform.position,
            Vec3::new(12.0, 5.0, -18.0)
        );

        assert_eq!(
            scene.reparent_node(group, obelisk),
            Err(SceneError::CyclicHierarchyDetected)
        );
    }
}
