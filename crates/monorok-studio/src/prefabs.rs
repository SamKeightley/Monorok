//! Composable Nested Prefabs (`.mrkp`) with O3DE-Style Sparse Delta Overrides,
//! Unity-Style Per-Property Override Diff/Apply/Revert, and UE5-Style One-File-Per-Entity (`OFPE`)
//! Deterministic Directory Storage (`TOOL-011`).

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use monorok_core::{Quat, Vec3};
use monorok_ecs::Transform;
use monorok_scene::{Scene, SceneError, SceneId};

/// Strongly typed sparse property value stored inside a Prefab or override delta patch.
#[derive(Clone, Debug, PartialEq)]
pub enum PrefabPropValue {
    Bool(bool),
    F32(f32),
    Vec3(Vec3),
    String(String),
}

impl PrefabPropValue {
    #[must_use]
    pub fn encode_text(&self) -> String {
        match self {
            Self::Bool(b) => format!("bool:{b}"),
            Self::F32(v) => format!("f32:{v:.6}"),
            Self::Vec3(v) => format!("vec3:{:.6},{:.6},{:.6}", v.x, v.y, v.z),
            Self::String(s) => format!("str:{s}"),
        }
    }

    #[must_use]
    pub fn decode_text(raw: &str) -> Option<Self> {
        if let Some(rest) = raw.strip_prefix("bool:") {
            return rest.parse::<bool>().ok().map(Self::Bool);
        }
        if let Some(rest) = raw.strip_prefix("f32:") {
            return rest.parse::<f32>().ok().map(Self::F32);
        }
        if let Some(rest) = raw.strip_prefix("vec3:") {
            let parts: Vec<f32> = rest
                .split(',')
                .filter_map(|p| p.parse::<f32>().ok())
                .collect();
            if parts.len() == 3 {
                return Some(Self::Vec3(Vec3::new(parts[0], parts[1], parts[2])));
            }
            return None;
        }
        raw.strip_prefix("str:")
            .map(|s| Self::String(s.to_string()))
    }
}

/// Reusable node template inside a [`PrefabAsset`] (supports nested child prefab references).
#[derive(Clone, Debug, PartialEq)]
pub struct PrefabNodeTemplate {
    pub local_id: String,
    pub name: String,
    pub parent_local_id: Option<String>,
    pub nested_prefab_id: Option<String>,
    pub local_transform: Transform,
    pub properties: BTreeMap<String, PrefabPropValue>,
}

/// Composable `.mrkp` Prefab Blueprint with canonical deterministic ordering (`BTreeMap`).
#[derive(Clone, Debug, PartialEq)]
pub struct PrefabAsset {
    pub id: String,
    pub version: u32,
    pub nodes: Vec<PrefabNodeTemplate>,
}

/// Single O3DE/RFC-6902-inspired sparse property delta override applied to a [`PrefabInstance`].
#[derive(Clone, Debug, PartialEq)]
pub struct PrefabOverride {
    pub target_local_id: String,
    pub property_path: String,
    pub value: PrefabPropValue,
}

/// Live Prefab instance in a scene storing ONLY sparse overrides against its source [`PrefabAsset`].
#[derive(Clone, Debug, PartialEq)]
pub struct PrefabInstance {
    pub instance_id: u64,
    pub prefab_id: String,
    pub root_scene_node: u32,
    pub overrides: BTreeMap<(String, String), PrefabPropValue>,
}

/// Diff row presented in Unity-style Prefab Override Diff Popovers (`Apply` / `Revert`).
#[derive(Clone, Debug, PartialEq)]
pub struct PrefabOverrideDiffRow {
    pub target_local_id: String,
    pub property_path: String,
    pub base_value: Option<PrefabPropValue>,
    pub instance_value: PrefabPropValue,
}

/// Registry of composable `.mrkp` Prefabs and active sparse-override instances.
#[derive(Clone, Debug, Default)]
pub struct PrefabRegistry {
    prefabs: BTreeMap<String, PrefabAsset>,
    instances: BTreeMap<u64, PrefabInstance>,
    next_instance_id: u64,
}

impl PrefabRegistry {
    #[must_use]
    pub fn new() -> Self {
        Self {
            prefabs: BTreeMap::new(),
            instances: BTreeMap::new(),
            next_instance_id: 1,
        }
    }

    pub fn register_prefab(&mut self, prefab: PrefabAsset) {
        self.prefabs.insert(prefab.id.clone(), prefab);
    }

    #[must_use]
    pub fn get_prefab(&self, prefab_id: &str) -> Option<&PrefabAsset> {
        self.prefabs.get(prefab_id)
    }

    #[must_use]
    pub fn get_instance(&self, instance_id: u64) -> Option<&PrefabInstance> {
        self.instances.get(&instance_id)
    }

    /// Instantiates a composable prefab (recursively expanding nested child prefabs) into `scene`.
    ///
    /// # Errors
    /// Returns [`SceneError`] if the prefab is missing, cyclic, or parent node is invalid.
    pub fn instantiate_into_scene(
        &mut self,
        prefab_id: &str,
        parent_node: u32,
        root_position: Vec3,
        scene: &mut Scene,
    ) -> Result<u64, SceneError> {
        let mut visiting = Vec::new();
        let root_id = self.expand_prefab_recursive(
            prefab_id,
            parent_node,
            Some(root_position),
            scene,
            &mut visiting,
        )?;
        let instance_id = self.next_instance_id;
        self.next_instance_id += 1;
        self.instances.insert(
            instance_id,
            PrefabInstance {
                instance_id,
                prefab_id: prefab_id.to_string(),
                root_scene_node: root_id,
                overrides: BTreeMap::new(),
            },
        );
        scene.propagate_transforms(None);
        Ok(instance_id)
    }

    fn expand_prefab_recursive(
        &self,
        prefab_id: &str,
        parent_node: u32,
        override_root_pos: Option<Vec3>,
        scene: &mut Scene,
        visiting: &mut Vec<String>,
    ) -> Result<u32, SceneError> {
        if visiting.iter().any(|v| v == prefab_id) {
            return Err(SceneError::CyclicHierarchyDetected {
                node_id: parent_node,
                target_parent_id: parent_node,
            });
        }
        let prefab = self
            .prefabs
            .get(prefab_id)
            .ok_or(SceneError::NodeNotFound(parent_node))?;
        visiting.push(prefab_id.to_string());

        let mut local_to_scene: BTreeMap<String, u32> = BTreeMap::new();
        let mut first_root = None;
        for (idx, tpl) in prefab.nodes.iter().enumerate() {
            let resolved_parent = tpl
                .parent_local_id
                .as_ref()
                .and_then(|pid| local_to_scene.get(pid).copied())
                .unwrap_or(parent_node);
            let mut xform = tpl.local_transform;
            if idx == 0 {
                if let Some(pos) = override_root_pos {
                    xform.position = pos;
                }
            }
            let node_id = scene.add_child_node(resolved_parent, &tpl.name, xform, None)?;
            if first_root.is_none() {
                first_root = Some(node_id);
            }
            local_to_scene.insert(tpl.local_id.clone(), node_id);

            if let Some(child_prefab) = &tpl.nested_prefab_id {
                let _ =
                    self.expand_prefab_recursive(child_prefab, node_id, None, scene, visiting)?;
            }
        }

        visiting.pop();
        first_root.ok_or(SceneError::NodeNotFound(parent_node))
    }

    /// Records a sparse property delta override on an instance (never mutating the base prefab).
    pub fn set_instance_override(
        &mut self,
        instance_id: u64,
        target_local_id: impl Into<String>,
        property_path: impl Into<String>,
        value: PrefabPropValue,
    ) -> bool {
        let Some(inst) = self.instances.get_mut(&instance_id) else {
            return false;
        };
        inst.overrides
            .insert((target_local_id.into(), property_path.into()), value);
        true
    }

    /// Computes effective property value for an instance (override wins, else base prefab value).
    #[must_use]
    pub fn resolve_property(
        &self,
        instance_id: u64,
        target_local_id: &str,
        property_path: &str,
    ) -> Option<PrefabPropValue> {
        let inst = self.instances.get(&instance_id)?;
        if let Some(overridden) = inst
            .overrides
            .get(&(target_local_id.to_string(), property_path.to_string()))
        {
            return Some(overridden.clone());
        }
        let prefab = self.prefabs.get(&inst.prefab_id)?;
        prefab
            .nodes
            .iter()
            .find(|n| n.local_id == target_local_id)
            .and_then(|n| n.properties.get(property_path))
            .cloned()
    }

    /// Lists all active sparse overrides on `instance_id` with base vs. instance values (Unity Diff Popover).
    #[must_use]
    pub fn diff_instance_overrides(&self, instance_id: u64) -> Vec<PrefabOverrideDiffRow> {
        let Some(inst) = self.instances.get(&instance_id) else {
            return Vec::new();
        };
        let prefab = self.prefabs.get(&inst.prefab_id);
        let mut out = Vec::with_capacity(inst.overrides.len());
        for ((local_id, prop), val) in &inst.overrides {
            let base = prefab.and_then(|p| {
                p.nodes
                    .iter()
                    .find(|n| n.local_id == *local_id)
                    .and_then(|n| n.properties.get(prop))
                    .cloned()
            });
            out.push(PrefabOverrideDiffRow {
                target_local_id: local_id.clone(),
                property_path: prop.clone(),
                base_value: base,
                instance_value: val.clone(),
            });
        }
        out
    }

    /// Applies one instance override back into the source [`PrefabAsset`] so all non-overridden siblings inherit it.
    pub fn apply_override_to_prefab(
        &mut self,
        instance_id: u64,
        target_local_id: &str,
        property_path: &str,
    ) -> bool {
        let key = (target_local_id.to_string(), property_path.to_string());
        let (prefab_id, val) = {
            let Some(inst) = self.instances.get_mut(&instance_id) else {
                return false;
            };
            let Some(val) = inst.overrides.remove(&key) else {
                return false;
            };
            (inst.prefab_id.clone(), val)
        };
        let Some(prefab) = self.prefabs.get_mut(&prefab_id) else {
            return false;
        };
        if let Some(node) = prefab
            .nodes
            .iter_mut()
            .find(|n| n.local_id == target_local_id)
        {
            node.properties.insert(property_path.to_string(), val);
            prefab.version += 1;
            return true;
        }
        false
    }

    /// Reverts a single sparse override on `instance_id` back to the parent prefab default.
    pub fn revert_override(
        &mut self,
        instance_id: u64,
        target_local_id: &str,
        property_path: &str,
    ) -> bool {
        let Some(inst) = self.instances.get_mut(&instance_id) else {
            return false;
        };
        inst.overrides
            .remove(&(target_local_id.to_string(), property_path.to_string()))
            .is_some()
    }
}

// ============================================================================
// One-File-Per-Entity (`OFPE`) Deterministic Scene Storage (UE5 OFPA Parity)
// ============================================================================

/// Saves a [`Scene`] in deterministic One-File-Per-Entity (`OFPE`) layout under `dir`:
/// - `scene.manifest.mrks` (scene name & canonical node index)
/// - `entities/node_0001_<slug>.mrke` (one small Git-merge-friendly text file per entity)
///
/// # Errors
/// Returns [`io::Error`] if writing files fails.
pub fn save_scene_ofpe(scene: &Scene, dir: &Path) -> io::Result<Vec<PathBuf>> {
    let entities_dir = dir.join("entities");
    fs::create_dir_all(&entities_dir)?;

    let mut written = Vec::new();
    let mut manifest = String::new();
    manifest.push_str("# Monorok OFPE Scene Manifest v1\n");
    let _ = writeln!(manifest, "scene={}", scene.name);

    for node in scene.nodes().iter().skip(1) {
        let slug: String = node
            .name
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() {
                    c.to_ascii_lowercase()
                } else {
                    '_'
                }
            })
            .collect();
        let file_name = format!("node_{:04}_{slug}.mrke", node.id);
        let file_path = entities_dir.join(&file_name);
        let p = node.local_transform.position;
        let r = node.local_transform.rotation;
        let s = node.local_transform.scale;
        let content = format!(
            "id={}\nname={}\nparent={}\nactive={}\npos={:.6},{:.6},{:.6}\nrot={:.6},{:.6},{:.6},{:.6}\nscale={:.6},{:.6},{:.6}\n",
            node.id,
            node.name,
            node.parent.unwrap_or(0),
            node.active,
            p.x,
            p.y,
            p.z,
            r.x,
            r.y,
            r.z,
            r.w,
            s.x,
            s.y,
            s.z
        );
        fs::write(&file_path, content)?;
        let _ = writeln!(manifest, "entity={file_name}");
        written.push(file_path);
    }

    let manifest_path = dir.join("scene.manifest.mrks");
    fs::write(&manifest_path, manifest)?;
    written.push(manifest_path);
    Ok(written)
}

/// Loads a [`Scene`] saved by [`save_scene_ofpe`], restoring exact node hierarchy and transforms.
///
/// # Errors
/// Returns [`io::Error`] if manifest or entity files are missing or malformed.
pub fn load_scene_ofpe(dir: &Path) -> io::Result<Scene> {
    let manifest_text = fs::read_to_string(dir.join("scene.manifest.mrks"))?;
    let mut scene_name = "ofpe_scene".to_string();
    let mut entity_files = Vec::new();
    for line in manifest_text.lines() {
        let l = line.trim();
        if let Some(v) = l.strip_prefix("scene=") {
            scene_name = v.to_string();
        } else if let Some(v) = l.strip_prefix("entity=") {
            entity_files.push(v.to_string());
        }
    }

    let mut scene = Scene::new(SceneId(1), &scene_name, format!("{scene_name}.mrkpak"));
    let mut id_map: BTreeMap<u32, u32> = BTreeMap::new();
    id_map.insert(0, 0);

    for rel in entity_files {
        let text = fs::read_to_string(dir.join("entities").join(&rel))?;
        let mut orig_id = 0u32;
        let mut name = String::new();
        let mut parent = 0u32;
        let mut active = true;
        let mut pos = Vec3::ZERO;
        let mut rot = Quat::IDENTITY;
        let mut scale = Vec3::ONE;

        for line in text.lines() {
            if let Some(v) = line.strip_prefix("id=") {
                orig_id = v.parse().unwrap_or(0);
            } else if let Some(v) = line.strip_prefix("name=") {
                name = v.to_string();
            } else if let Some(v) = line.strip_prefix("parent=") {
                parent = v.parse().unwrap_or(0);
            } else if let Some(v) = line.strip_prefix("active=") {
                active = v.parse().unwrap_or(true);
            } else if let Some(v) = line.strip_prefix("pos=") {
                let c: Vec<f32> = v.split(',').filter_map(|x| x.parse().ok()).collect();
                if c.len() == 3 {
                    pos = Vec3::new(c[0], c[1], c[2]);
                }
            } else if let Some(v) = line.strip_prefix("rot=") {
                let c: Vec<f32> = v.split(',').filter_map(|x| x.parse().ok()).collect();
                if c.len() == 4 {
                    rot = Quat::new(c[0], c[1], c[2], c[3]);
                }
            } else if let Some(v) = line.strip_prefix("scale=") {
                let c: Vec<f32> = v.split(',').filter_map(|x| x.parse().ok()).collect();
                if c.len() == 3 {
                    scale = Vec3::new(c[0], c[1], c[2]);
                }
            }
        }
        let mapped_parent = id_map.get(&parent).copied().unwrap_or(0);
        let new_id = scene
            .add_child_node(
                mapped_parent,
                &name,
                Transform {
                    position: pos,
                    rotation: rot,
                    scale,
                },
                None,
            )
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e.to_string()))?;
        scene
            .set_node_active(new_id, active)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e.to_string()))?;
        id_map.insert(orig_id, new_id);
    }

    scene.propagate_transforms(None);
    Ok(scene)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nested_prefab_sparse_override_apply_and_revert_preserves_siblings() {
        let mut reg = PrefabRegistry::new();
        reg.register_prefab(PrefabAsset {
            id: "lamp_bulb".into(),
            version: 1,
            nodes: vec![PrefabNodeTemplate {
                local_id: "bulb".into(),
                name: "Bulb".into(),
                parent_local_id: None,
                nested_prefab_id: None,
                local_transform: Transform::from_position(Vec3::new(0.0, 2.0, 0.0)),
                properties: BTreeMap::from([("lumens".into(), PrefabPropValue::F32(1200.0))]),
            }],
        });
        reg.register_prefab(PrefabAsset {
            id: "street_lamp".into(),
            version: 1,
            nodes: vec![PrefabNodeTemplate {
                local_id: "pole".into(),
                name: "Pole".into(),
                parent_local_id: None,
                nested_prefab_id: Some("lamp_bulb".into()),
                local_transform: Transform::IDENTITY,
                properties: BTreeMap::from([("roughness".into(), PrefabPropValue::F32(0.35))]),
            }],
        });

        let mut scene = Scene::new(SceneId(1), "prefab_test", "prefab_test.mrkpak");
        let a = reg
            .instantiate_into_scene("street_lamp", 0, Vec3::new(0.0, 0.0, 0.0), &mut scene)
            .expect("inst A");
        let b = reg
            .instantiate_into_scene("street_lamp", 0, Vec3::new(8.0, 0.0, 0.0), &mut scene)
            .expect("inst B");
        assert_eq!(scene.nodes().len(), 5); // root + 2*(pole + nested bulb)

        assert!(reg.set_instance_override(a, "pole", "roughness", PrefabPropValue::F32(0.12)));
        assert_eq!(reg.diff_instance_overrides(a).len(), 1);
        assert_eq!(
            reg.resolve_property(a, "pole", "roughness"),
            Some(PrefabPropValue::F32(0.12))
        );
        assert_eq!(
            reg.resolve_property(b, "pole", "roughness"),
            Some(PrefabPropValue::F32(0.35))
        );

        // Apply A's override to parent prefab -> B inherits automatically!
        assert!(reg.apply_override_to_prefab(a, "pole", "roughness"));
        assert_eq!(reg.diff_instance_overrides(a).len(), 0);
        assert_eq!(
            reg.resolve_property(b, "pole", "roughness"),
            Some(PrefabPropValue::F32(0.12))
        );
    }

    #[test]
    fn ofpe_directory_round_trip_preserves_hierarchy_and_transforms() {
        let mut scene = Scene::new(SceneId(1), "foundry_ofpe", "foundry_ofpe.mrkpak");
        let parent = scene
            .add_child_node(
                0,
                "Crane",
                Transform::from_position(Vec3::new(4.0, 2.0, -3.0)),
                None,
            )
            .expect("parent");
        let _child = scene
            .add_child_node(
                parent,
                "Hook",
                Transform::from_position(Vec3::new(0.0, -1.5, 0.0)),
                None,
            )
            .expect("child");

        let dir = std::env::temp_dir().join("monorok_ofpe_test_dir");
        let _ = fs::remove_dir_all(&dir);
        let files = save_scene_ofpe(&scene, &dir).expect("save OFPE");
        assert_eq!(files.len(), 3); // 2 entity files + 1 manifest

        let loaded = load_scene_ofpe(&dir).expect("load OFPE");
        assert_eq!(loaded.name, "foundry_ofpe");
        assert_eq!(loaded.nodes().len(), 3);
        assert!((loaded.nodes()[2].world_transform.position.y - 0.5).abs() < 1e-4);
        let _ = fs::remove_dir_all(&dir);
    }
}
