//! Unified Multi-Object Reflection Inspector & Godot-Style Navigation History (`TOOL-011`).
//!
//! Supports batch-editing heterogeneous selections (reporting `Uniform` vs `Mixed` `—` values),
//! browser-style Back/Forward sub-resource history, search filtering, and default-override flags.

use std::collections::BTreeMap;

use monorok_ecs::{ReflectedFieldKind, World};
use monorok_scene::Scene;

use crate::{InspectedField, StudioEditor};

/// Batch-inspected field value across `1..N` selected entities (Unity multi-edit parity).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BatchFieldValue {
    Uniform(String),
    Mixed { distinct_count: usize },
}

/// Aggregated property row for single or multi-object inspection.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BatchInspectedField {
    pub component: &'static str,
    pub field: &'static str,
    pub kind: ReflectedFieldKind,
    pub value: BatchFieldValue,
}

/// Target address stored inside the Godot-style Inspector Back/Forward history stack.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum InspectorTarget {
    SceneNode(u32),
    MultiSelection(Vec<u32>),
    MaterialSlot(u32),
    PrefabAsset(String),
    SiMatterPreset(String),
}

/// Browser-style Back/Forward Inspector navigation stack (Godot 4 Inspector history parity).
#[derive(Clone, Debug, Default)]
pub struct InspectorHistory {
    entries: Vec<InspectorTarget>,
    cursor: Option<usize>,
}

impl InspectorHistory {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            entries: Vec::new(),
            cursor: None,
        }
    }

    pub fn push(&mut self, target: InspectorTarget) {
        if self.current() == Some(&target) {
            return;
        }
        if let Some(idx) = self.cursor {
            self.entries.truncate(idx + 1);
        }
        self.entries.push(target);
        if self.entries.len() > 64 {
            let overflow = self.entries.len() - 64;
            self.entries.drain(0..overflow);
        }
        self.cursor = Some(self.entries.len() - 1);
    }

    #[must_use]
    pub fn current(&self) -> Option<&InspectorTarget> {
        self.cursor.and_then(|i| self.entries.get(i))
    }

    #[must_use]
    pub fn can_go_back(&self) -> bool {
        self.cursor.is_some_and(|i| i > 0)
    }

    #[must_use]
    pub fn can_go_forward(&self) -> bool {
        self.cursor.is_some_and(|i| i + 1 < self.entries.len())
    }

    pub fn go_back(&mut self) -> Option<&InspectorTarget> {
        if let Some(i) = self.cursor {
            if i > 0 {
                self.cursor = Some(i - 1);
            }
        }
        self.current()
    }

    pub fn go_forward(&mut self) -> Option<&InspectorTarget> {
        if let Some(i) = self.cursor {
            if i + 1 < self.entries.len() {
                self.cursor = Some(i + 1);
            }
        }
        self.current()
    }
}

/// Inspects `node_ids` across `scene` + `world`, merging common reflected fields into
/// `Uniform` or `Mixed` (`—`) batch rows and applying an optional case-insensitive `filter`.
#[must_use]
pub fn inspect_batch_selection(
    scene: &Scene,
    world: &World,
    node_ids: &[u32],
    filter: &str,
) -> Vec<BatchInspectedField> {
    if node_ids.is_empty() {
        return Vec::new();
    }
    let query = filter.trim().to_ascii_lowercase();
    let mut grouped: BTreeMap<(&'static str, &'static str), (ReflectedFieldKind, Vec<String>)> =
        BTreeMap::new();

    for &nid in node_ids {
        let mut temp = StudioEditor::new();
        temp.selected_node = Some(nid);
        let fields: Vec<InspectedField> = temp.inspect_selected(scene, world);
        for f in fields {
            if !query.is_empty()
                && !f.component.to_ascii_lowercase().contains(&query)
                && !f.field.to_ascii_lowercase().contains(&query)
            {
                continue;
            }
            let entry = grouped
                .entry((f.component, f.field))
                .or_insert_with(|| (f.kind, Vec::new()));
            entry.1.push(f.value_text);
        }
    }

    grouped
        .into_iter()
        .map(|((component, field), (kind, vals))| {
            let first = vals.first().cloned().unwrap_or_default();
            let mut distinct = vals;
            distinct.sort();
            distinct.dedup();
            let value = if distinct.len() <= 1 {
                BatchFieldValue::Uniform(first)
            } else {
                BatchFieldValue::Mixed {
                    distinct_count: distinct.len(),
                }
            };
            BatchInspectedField {
                component,
                field,
                kind,
                value,
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use monorok_core::Vec3;
    use monorok_ecs::Transform;
    use monorok_scene::SceneId;

    #[test]
    fn inspector_history_supports_browser_back_forward_navigation() {
        let mut hist = InspectorHistory::new();
        hist.push(InspectorTarget::SceneNode(1));
        hist.push(InspectorTarget::MaterialSlot(4));
        hist.push(InspectorTarget::PrefabAsset("street_lamp".into()));

        assert!(hist.can_go_back());
        assert!(!hist.can_go_forward());
        assert_eq!(hist.go_back(), Some(&InspectorTarget::MaterialSlot(4)));
        assert!(hist.can_go_forward());
        assert_eq!(
            hist.go_forward(),
            Some(&InspectorTarget::PrefabAsset("street_lamp".into()))
        );
    }

    #[test]
    fn batch_inspector_reports_mixed_positions_and_uniform_scales() {
        let mut world = World::new();
        let mut scene = Scene::new(SceneId(1), "batch_test", "batch_test.mrkpak");
        let e1 = world.spawn();
        let e2 = world.spawn();
        world
            .transforms
            .insert(e1, Transform::from_position(Vec3::new(1.0, 0.0, 0.0)));
        world
            .transforms
            .insert(e2, Transform::from_position(Vec3::new(5.0, 0.0, 0.0)));
        let n1 = scene
            .add_child_node(
                0,
                "A",
                Transform::from_position(Vec3::new(1.0, 0.0, 0.0)),
                Some(e1),
            )
            .expect("n1");
        let n2 = scene
            .add_child_node(
                0,
                "B",
                Transform::from_position(Vec3::new(5.0, 0.0, 0.0)),
                Some(e2),
            )
            .expect("n2");

        let rows = inspect_batch_selection(&scene, &world, &[n1, n2], "Transform");
        let pos = rows
            .iter()
            .find(|r| r.field == "position")
            .expect("position row");
        assert_eq!(pos.value, BatchFieldValue::Mixed { distinct_count: 2 });
        let scale = rows.iter().find(|r| r.field == "scale").expect("scale row");
        assert!(matches!(scale.value, BatchFieldValue::Uniform(_)));
    }
}
