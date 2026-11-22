//! Deterministic Git-mergeable `.mrks` text scene serialization (`SER-001`), prefab property
//! overrides (`SER-002`), and versioned save-game schema migrations (`SER-003`).

use std::collections::BTreeMap;
use std::fmt::Write as _;

use monorok_core::{Quat, Vec3};
use monorok_ecs::Transform;

use crate::{Prefab, Scene, SceneError, SceneId};

/// Per-instance property override applied on top of a [`Prefab`] node (`SER-002`).
#[derive(Clone, Debug, PartialEq)]
pub struct PrefabPropertyOverride {
    pub prefab_node_index: usize,
    pub position_override: Option<Vec3>,
    pub scale_override: Option<Vec3>,
    pub active_override: Option<bool>,
}

/// Applies `overrides` onto a [`Prefab`] instance under `parent_id` (`SER-002`).
///
/// # Errors
/// Returns [`SceneError`] if `parent_id` is invalid.
pub fn instantiate_prefab_with_overrides(
    scene: &mut Scene,
    parent_id: u32,
    prefab: &Prefab,
    instance_offset: Transform,
    overrides: &[PrefabPropertyOverride],
) -> Result<Vec<u32>, SceneError> {
    let mut patched = prefab.clone();
    for ov in overrides {
        if let Some(node_desc) = patched.nodes.get_mut(ov.prefab_node_index) {
            if let Some(pos) = ov.position_override {
                node_desc.local_transform.position = pos;
            }
            if let Some(sc) = ov.scale_override {
                node_desc.local_transform.scale = sc;
            }
        }
    }
    let created = scene.instantiate_prefab(parent_id, &patched, instance_offset, None)?;
    for ov in overrides {
        if let (Some(&scene_node_id), Some(active)) =
            (created.get(ov.prefab_node_index), ov.active_override)
        {
            scene.set_node_active(scene_node_id, active)?;
        }
    }
    Ok(created)
}

/// Exports `scene` into a deterministic, human-readable `.mrks` text format designed for clean
/// line-by-line Git diffs and merges (`SER-001`).
#[must_use]
pub fn serialize_scene_to_mrks(scene: &Scene) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "mrks_version = 1");
    let _ = writeln!(out, "scene_id = {}", scene.id.0);
    let _ = writeln!(out, "scene_name = {}", scene.name);
    let _ = writeln!(out, "asset_pack = {}", scene.asset_pack);

    for node in scene.nodes().iter().skip(1) {
        let p = node.local_transform.position;
        let q = node.local_transform.rotation;
        let s = node.local_transform.scale;
        let parent = node.parent.unwrap_or(0);
        let _ = writeln!(
            out,
            "node {} | parent={} | active={} | pos={:.4},{:.4},{:.4} | rot={:.4},{:.4},{:.4},{:.4} | scale={:.4},{:.4},{:.4} | name={}",
            node.id, parent, u8::from(node.active), p.x, p.y, p.z, q.x, q.y, q.z, q.w, s.x, s.y, s.z, node.name
        );
    }
    out
}

fn parse_floats(csv: &str) -> Vec<f32> {
    csv.split(',')
        .filter_map(|part| part.trim().parse::<f32>().ok())
        .collect()
}

/// Parses a `.mrks` text scene back into a [`Scene`] (`SER-001`).
///
/// # Errors
/// Returns [`SceneError`] if parent references are invalid.
pub fn deserialize_scene_from_mrks(src: &str) -> Result<Scene, SceneError> {
    let mut scene_id = SceneId(1);
    let mut scene_name = "Untitled".to_string();
    let mut asset_pack = "scenes/untitled.mrk".to_string();
    let mut node_lines = Vec::new();

    for raw_line in src.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if let Some(rest) = line.strip_prefix("scene_id = ") {
            scene_id = SceneId(rest.trim().parse().unwrap_or(1));
        } else if let Some(rest) = line.strip_prefix("scene_name = ") {
            scene_name = rest.trim().to_string();
        } else if let Some(rest) = line.strip_prefix("asset_pack = ") {
            asset_pack = rest.trim().to_string();
        } else if line.starts_with("node ") {
            node_lines.push(line);
        }
    }

    let mut scene = Scene::new(scene_id, scene_name, asset_pack);
    for line in node_lines {
        let mut parent = 0u32;
        let mut active = true;
        let mut pos = Vec3::ZERO;
        let mut rot = Quat::IDENTITY;
        let mut scale = Vec3::ONE;
        let mut name = "Node".to_string();

        for seg in line.split('|').skip(1) {
            let trimmed = seg.trim();
            if let Some(v) = trimmed.strip_prefix("parent=") {
                parent = v.parse().unwrap_or(0);
            } else if let Some(v) = trimmed.strip_prefix("active=") {
                active = v != "0";
            } else if let Some(v) = trimmed.strip_prefix("pos=") {
                let f = parse_floats(v);
                if f.len() == 3 {
                    pos = Vec3::new(f[0], f[1], f[2]);
                }
            } else if let Some(v) = trimmed.strip_prefix("rot=") {
                let f = parse_floats(v);
                if f.len() == 4 {
                    rot = Quat::new(f[0], f[1], f[2], f[3]).normalize();
                }
            } else if let Some(v) = trimmed.strip_prefix("scale=") {
                let f = parse_floats(v);
                if f.len() == 3 {
                    scale = Vec3::new(f[0], f[1], f[2]);
                }
            } else if let Some(v) = trimmed.strip_prefix("name=") {
                name = v.to_string();
            }
        }
        let nid = scene.add_child_node(
            parent,
            name,
            Transform {
                position: pos,
                rotation: rot,
                scale,
            },
            None,
        )?;
        scene.set_node_active(nid, active)?;
    }
    Ok(scene)
}

// ============================================================================
// Versioned Save-Game Container & Schema Migration (`SER-003`)
// ============================================================================

/// Versioned deterministic key-value save file payload (`SER-003`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SaveGameData {
    pub schema_version: u32,
    pub entries: BTreeMap<String, String>,
}

type MigrationFn = fn(&mut BTreeMap<String, String>);

/// Chains incremental `v -> v + 1` migration callbacks so old player saves never break (`SER-003`).
#[derive(Clone, Default)]
pub struct SaveMigrationRegistry {
    pub current_version: u32,
    migrators: BTreeMap<u32, MigrationFn>,
}

impl std::fmt::Debug for SaveMigrationRegistry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SaveMigrationRegistry")
            .field("current_version", &self.current_version)
            .field("registered_steps", &self.migrators.len())
            .finish()
    }
}

impl SaveMigrationRegistry {
    #[must_use]
    pub const fn new(current_version: u32) -> Self {
        Self {
            current_version,
            migrators: BTreeMap::new(),
        }
    }

    pub fn register_step(&mut self, from_version: u32, migrator: MigrationFn) {
        self.migrators.insert(from_version, migrator);
    }

    /// Upgrades `save` step-by-step up to `self.current_version`.
    pub fn upgrade_to_current(&self, save: &mut SaveGameData) -> bool {
        while save.schema_version < self.current_version {
            let Some(&step_fn) = self.migrators.get(&save.schema_version) else {
                return false;
            };
            step_fn(&mut save.entries);
            save.schema_version += 1;
        }
        save.schema_version == self.current_version
    }
}
