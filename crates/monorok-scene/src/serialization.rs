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
            node.id,
            parent,
            u8::from(node.active),
            p.x,
            p.y,
            p.z,
            q.x,
            q.y,
            q.z,
            q.w,
            s.x,
            s.y,
            s.z,
            escape_mrks_name(&node.name)
        );
    }
    out
}

fn escape_mrks_name(name: &str) -> String {
    let mut out = String::with_capacity(name.len());
    for c in name.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '|' => out.push_str("\\|"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            other => out.push(other),
        }
    }
    out
}

fn unescape_mrks_name(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut chars = raw.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\\' {
            match chars.next() {
                Some('\\') => out.push('\\'),
                Some('|') => out.push('|'),
                Some('n') => out.push('\n'),
                Some('r') => out.push('\r'),
                Some(other) => {
                    out.push('\\');
                    out.push(other);
                }
                None => out.push('\\'),
            }
        } else {
            out.push(c);
        }
    }
    out
}

/// Splits on unescaped `|` so a name containing `|` cannot invent later fields.
fn split_mrks_fields(line: &str) -> Vec<&str> {
    let bytes = line.as_bytes();
    let mut fields = Vec::new();
    let mut start = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'\\' && i + 1 < bytes.len() {
            i += 2;
            continue;
        }
        if bytes[i] == b'|' {
            fields.push(&line[start..i]);
            start = i + 1;
        }
        i += 1;
    }
    fields.push(&line[start..]);
    fields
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
    scene.begin_deferred_propagation();
    let loaded = (|| -> Result<(), SceneError> {
        for line in node_lines {
            let fields = split_mrks_fields(line);
            let header = fields.first().copied().unwrap_or("").trim();
            let id_token = header.strip_prefix("node").unwrap_or(header).trim();
            let expected = scene.nodes().len() as u32;
            let id: u32 = id_token
                .parse()
                .map_err(|_| SceneError::InvalidSceneNodeId { id: 0, expected })?;
            if id != expected {
                return Err(SceneError::InvalidSceneNodeId { id, expected });
            }

            let mut parent = 0u32;
            let mut active = true;
            let mut pos = Vec3::ZERO;
            let mut rot = Quat::IDENTITY;
            let mut scale = Vec3::ONE;
            let mut name = "Node".to_string();

            for seg in fields.iter().skip(1) {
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
                    name = unescape_mrks_name(v);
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
        Ok(())
    })();
    scene.end_deferred_propagation(None);
    loaded?;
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

// ============================================================================
// Binary `.mrk` `SceneBinary` Payload Compiler (`SER-001`)
// ============================================================================

/// Compiles `scene` into a compact little-endian binary `SceneBinary` payload ready to wrap in a
/// 64B-aligned `.mrk` container (`SER-001`).
#[must_use]
pub fn encode_scene_binary_payload(scene: &Scene) -> Vec<u8> {
    let mut out = Vec::with_capacity(128 + scene.nodes().len() * 64);
    out.extend_from_slice(b"MSCB");
    out.extend_from_slice(&scene.id.0.to_le_bytes());

    let write_str = |buf: &mut Vec<u8>, s: &str| {
        let b = s.as_bytes();
        buf.extend_from_slice(&(b.len() as u16).to_le_bytes());
        buf.extend_from_slice(b);
    };
    write_str(&mut out, &scene.name);
    write_str(&mut out, &scene.asset_pack);

    let non_root = scene.nodes().len().saturating_sub(1) as u32;
    out.extend_from_slice(&non_root.to_le_bytes());
    for node in scene.nodes().iter().skip(1) {
        out.extend_from_slice(&node.parent.unwrap_or(0).to_le_bytes());
        out.push(u8::from(node.active));
        for f in [
            node.local_transform.position.x,
            node.local_transform.position.y,
            node.local_transform.position.z,
            node.local_transform.rotation.x,
            node.local_transform.rotation.y,
            node.local_transform.rotation.z,
            node.local_transform.rotation.w,
            node.local_transform.scale.x,
            node.local_transform.scale.y,
            node.local_transform.scale.z,
        ] {
            out.extend_from_slice(&f.to_le_bytes());
        }
        write_str(&mut out, &node.name);
    }
    out
}

/// Rehydrates a [`Scene`] from a compiled binary `SceneBinary` payload (`SER-001`).
///
/// # Errors
/// Returns [`SceneError`] if payload framing or hierarchy indices are invalid.
pub fn decode_scene_binary_payload(bytes: &[u8]) -> Result<Scene, SceneError> {
    if bytes.len() < 16 || &bytes[0..4] != b"MSCB" {
        return Err(SceneError::NodeNotFound(0));
    }
    let scene_id = SceneId(u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]));
    let mut pos = 8usize;

    let read_str = |pos: &mut usize| -> Option<String> {
        let len_slice = bytes.get(*pos..*pos + 2)?;
        let len = u16::from_le_bytes([len_slice[0], len_slice[1]]) as usize;
        *pos += 2;
        let str_slice = bytes.get(*pos..*pos + len)?;
        *pos += len;
        Some(String::from_utf8_lossy(str_slice).into_owned())
    };
    let scene_name = read_str(&mut pos).ok_or(SceneError::NodeNotFound(0))?;
    let asset_pack = read_str(&mut pos).ok_or(SceneError::NodeNotFound(0))?;
    let cnt_slice = bytes.get(pos..pos + 4).ok_or(SceneError::NodeNotFound(0))?;
    let count = u32::from_le_bytes([cnt_slice[0], cnt_slice[1], cnt_slice[2], cnt_slice[3]]);
    pos += 4;

    let mut scene = Scene::new(scene_id, scene_name, asset_pack);
    scene.begin_deferred_propagation();
    let mut failed: Option<SceneError> = None;
    for _ in 0..count {
        let Some(hdr) = bytes.get(pos..pos + 45) else {
            failed = Some(SceneError::NodeNotFound(0));
            break;
        };
        let parent = u32::from_le_bytes([hdr[0], hdr[1], hdr[2], hdr[3]]);
        let active = hdr[4] != 0;
        let read_f32 = |idx: usize| -> f32 {
            let off = 5 + idx * 4;
            f32::from_le_bytes([hdr[off], hdr[off + 1], hdr[off + 2], hdr[off + 3]])
        };
        let tr = Transform {
            position: Vec3::new(read_f32(0), read_f32(1), read_f32(2)),
            rotation: Quat::new(read_f32(3), read_f32(4), read_f32(5), read_f32(6)).normalize(),
            scale: Vec3::new(read_f32(7), read_f32(8), read_f32(9)),
        };
        pos += 45;
        let Some(name) = read_str(&mut pos) else {
            failed = Some(SceneError::NodeNotFound(0));
            break;
        };
        match scene.add_child_node(parent, name, tr, None) {
            Ok(nid) => {
                if let Err(err) = scene.set_node_active(nid, active) {
                    failed = Some(err);
                    break;
                }
            }
            Err(err) => {
                failed = Some(err);
                break;
            }
        }
    }
    scene.end_deferred_propagation(None);
    if let Some(err) = failed {
        return Err(err);
    }
    Ok(scene)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mrks_roundtrip_keeps_ids_and_does_not_let_a_name_rewrite_the_parent() {
        let mut scene = Scene::new(SceneId(3), "Gate", "scenes/gate.mrk");
        let id = scene
            .add_child_node(
                0,
                "Door | parent=9\nWing",
                Transform::from_xyz(1.0, 2.0, 3.0),
                None,
            )
            .unwrap();
        let text = serialize_scene_to_mrks(&scene);
        let loaded = deserialize_scene_from_mrks(&text).unwrap();
        let node = loaded.nodes().iter().find(|n| n.id == id).unwrap();
        assert_eq!(node.name, "Door | parent=9\nWing");
        assert_eq!(node.parent, Some(0));
        assert_eq!(node.local_transform.position, Vec3::new(1.0, 2.0, 3.0));
        assert_eq!(node.world_transform.position, Vec3::new(1.0, 2.0, 3.0));
    }

    #[test]
    fn mrks_rejects_forward_node_ids() {
        let src = "\
mrks_version = 1
scene_id = 1
scene_name = T
asset_pack = a.mrk
node 4 | parent=0 | active=1 | pos=0.0000,0.0000,0.0000 | rot=0.0000,0.0000,0.0000,1.0000 | scale=1.0000,1.0000,1.0000 | name=Late
";
        assert!(matches!(
            deserialize_scene_from_mrks(src),
            Err(SceneError::InvalidSceneNodeId { id: 4, expected: 1 })
        ));
    }
}
