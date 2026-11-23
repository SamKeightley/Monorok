#![forbid(unsafe_code)]
//! `monorok-studio`: Visual editor, reflection-driven inspector, asset browser, instant
//! Play-in-Editor (`PIE`), and live profiler / `FrameGraph` dock (`TOOL-003`..`TOOL-005`).
//!
//! Built 100% atop public `monorok-*` crates (`monorok-ecs`, `monorok-scene`, `monorok-ui`,
//! `monorok-render`, `monorok-assets`) with zero privileged backdoors (`TOOL-003`).

pub mod commands;
pub mod viewport;

pub use commands::{EditorCommand, EditorCommandStack};
pub use viewport::{EditorViewportCamera, GizmoMode, Ray3D};

use std::path::Path;

use monorok_assets::{map_mrk_slice, AssetKind};
use monorok_core::{MemoryBudgetTracker, Profiler, Quat, StableId, Vec2, Vec3};
use monorok_ecs::{Entity, ReflectedFieldKind, World, WorldSnapshot};
use monorok_render::FrameGraphReport;
use monorok_scene::{serialize_scene_to_mrks, Scene, SceneError};
use monorok_ui::{AccessRole, FlexDirection, UiNodeId, UiStyle, UiTree};

/// Single reflected property row surfaced in the Studio Inspector panel (`ENT-005`, `TOOL-003`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InspectedField {
    pub component: &'static str,
    pub field: &'static str,
    pub kind: ReflectedFieldKind,
    pub value_text: String,
}

/// Cooked `.mrk` entry discovered by the Studio Asset Browser (`TOOL-003`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AssetBrowserEntry {
    pub file_name: String,
    pub stable_id: StableId,
    pub kind: AssetKind,
    pub payload_bytes: u64,
}

/// Result of processing a pointer/mouse frame in [`StudioEditor::handle_pointer_frame`] (`TOOL-003`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StudioPointerOutcome {
    pub toggled_pie: bool,
    pub cycled_gizmo: bool,
    pub picked_outliner_node: Option<u32>,
    pub picked_viewport_node: Option<u32>,
    pub dragged_gizmo: bool,
}

#[derive(Clone, Debug)]
struct PieCheckpoint {
    scene: Scene,
    world: WorldSnapshot,
}

/// Complete Monorok Studio session managing viewport picking, hierarchy undo/redo, reflection
/// inspection, asset browsing, Play-in-Editor (`PIE`), and diagnostic docks (`TOOL-003`..`TOOL-005`).
#[derive(Clone, Debug, Default)]
pub struct StudioEditor {
    pub camera: EditorViewportCamera,
    pub gizmo_mode: GizmoMode,
    pub selected_node: Option<u32>,
    pub commands: EditorCommandStack,
    pub assets: Vec<AssetBrowserEntry>,
    pub memory_budgets: MemoryBudgetTracker,
    playing_in_editor: bool,
    pie_checkpoint: Option<PieCheckpoint>,
}

impl StudioEditor {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub const fn is_playing_in_editor(&self) -> bool {
        self.playing_in_editor
    }

    /// Ray-picks a node from `scene` at normalized viewport `uv` and selects it (`TOOL-003`).
    pub fn select_by_viewport_ray(
        &mut self,
        scene: &Scene,
        uv: Vec2,
        aspect_ratio: f32,
    ) -> Option<u32> {
        self.selected_node = self.camera.pick_scene_node(scene, uv, aspect_ratio, 0.75);
        self.selected_node
    }

    /// Cycles the active 3D viewport gizmo (`Select -> Translate -> Rotate -> Scale`) (`TOOL-003`).
    pub fn cycle_gizmo_mode(&mut self) -> GizmoMode {
        self.gizmo_mode = match self.gizmo_mode {
            GizmoMode::Select => GizmoMode::Translate,
            GizmoMode::Translate => GizmoMode::Rotate,
            GizmoMode::Rotate => GizmoMode::Scale,
            GizmoMode::Scale => GizmoMode::Select,
        };
        self.gizmo_mode
    }

    /// Applies an interactive gizmo manipulation (`Translate`, `Rotate`, or `Scale`) to
    /// `self.selected_node`, pushing a reversible [`EditorCommand::SetLocalTransform`] onto
    /// `self.commands` (`TOOL-003`).
    ///
    /// # Errors
    /// Returns [`SceneError`] if `self.selected_node` is invalid.
    pub fn apply_gizmo_delta(
        &mut self,
        scene: &mut Scene,
        world: Option<&mut World>,
        delta: f32,
    ) -> Result<bool, SceneError> {
        let Some(node_id) = self.selected_node else {
            return Ok(false);
        };
        if node_id == 0 || self.gizmo_mode == GizmoMode::Select || delta.abs() < 1e-6 {
            return Ok(false);
        }
        let before = scene
            .nodes()
            .get(node_id as usize)
            .ok_or(SceneError::NodeNotFound(node_id))?
            .local_transform;
        let mut after = before;
        match self.gizmo_mode {
            GizmoMode::Select => return Ok(false),
            GizmoMode::Translate => {
                after.position += Vec3::new(delta, 0.0, 0.0);
            }
            GizmoMode::Rotate => {
                after.rotation = (after.rotation * Quat::from_rotation_y(delta)).normalize();
            }
            GizmoMode::Scale => {
                let factor = (1.0 + delta).max(0.1);
                after.scale = (after.scale * factor).max(Vec3::splat(0.1));
            }
        }
        self.commands.execute(
            EditorCommand::SetLocalTransform {
                node_id,
                before,
                after,
            },
            scene,
            world,
        )?;
        Ok(true)
    }

    /// Processes interactive cursor clicks across Toolbar buttons, Hierarchy Outliner rows, and 3D
    /// Viewport ray-picking, plus left-drag gizmo manipulation with Undo/Redo (`TOOL-003`..`TOOL-005`).
    #[allow(clippy::too_many_arguments)]
    pub fn handle_pointer_frame(
        &mut self,
        ui: &UiTree,
        scene: &mut Scene,
        mut world: Option<&mut World>,
        cursor_x: f32,
        cursor_y: f32,
        viewport_w: f32,
        viewport_h: f32,
        left_just_pressed: bool,
        left_held: bool,
        drag_delta_x: f32,
    ) -> StudioPointerOutcome {
        let mut outcome = StudioPointerOutcome::default();
        if left_just_pressed {
            let nodes = ui.export_accessibility_tree();
            let hit = nodes.iter().rev().find(|n| {
                n.id.0 != 0
                    && !n.label.starts_with("StudioMainWorkspace")
                    && cursor_x >= n.bounds.x
                    && cursor_x <= n.bounds.x + n.bounds.width
                    && cursor_y >= n.bounds.y
                    && cursor_y <= n.bounds.y + n.bounds.height
            });
            if let Some(node) = hit {
                if node.role == AccessRole::Button
                    && (node.label.contains("Play") || node.label.contains("PIE"))
                {
                    if let Some(w_ref) = world.as_deref_mut() {
                        if self.playing_in_editor {
                            outcome.toggled_pie = self.stop_play_in_editor(scene, w_ref);
                        } else {
                            outcome.toggled_pie = self.enter_play_in_editor(scene, w_ref);
                        }
                    }
                    return outcome;
                }
                if node.role == AccessRole::Button && node.label.starts_with("Gizmo:") {
                    let _ = self.cycle_gizmo_mode();
                    outcome.cycled_gizmo = true;
                    return outcome;
                }
                if node.role == AccessRole::Button && node.label.starts_with('#') {
                    if let Some(id_tok) = node.label[1..].split_whitespace().next() {
                        if let Ok(nid) = id_tok.parse::<u32>() {
                            if (nid as usize) < scene.nodes().len() {
                                self.selected_node = Some(nid);
                                outcome.picked_outliner_node = Some(nid);
                                return outcome;
                            }
                        }
                    }
                }
                if !node.label.starts_with("Viewport3D") {
                    return outcome;
                }
            }
            let uv = Vec2::new(
                (cursor_x / viewport_w.max(1.0)).clamp(0.0, 1.0),
                (cursor_y / viewport_h.max(1.0)).clamp(0.0, 1.0),
            );
            outcome.picked_viewport_node =
                self.select_by_viewport_ray(scene, uv, viewport_w.max(1.0) / viewport_h.max(1.0));
            return outcome;
        }

        if left_held
            && !self.playing_in_editor
            && self.gizmo_mode != GizmoMode::Select
            && drag_delta_x.abs() > 0.25
        {
            if let Ok(true) = self.apply_gizmo_delta(scene, world, drag_delta_x * 0.02) {
                outcome.dragged_gizmo = true;
            }
        }
        outcome
    }

    /// Saves `scene` in deterministic diffable `.mrks` text format (`TOOL-003`, `AST-002`).
    ///
    /// # Errors
    /// Returns [`std::io::Error`] if writing `path` fails.
    pub fn save_scene_to_mrks_file(&self, scene: &Scene, path: &Path) -> std::io::Result<usize> {
        let text = serialize_scene_to_mrks(scene);
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(path, text.as_bytes())?;
        Ok(text.len())
    }

    fn format_builtin_field(
        world: &World,
        entity: Entity,
        comp: &str,
        field: &str,
    ) -> Option<String> {
        match (comp, field) {
            ("Transform", "position") => world.transforms.get(entity).map(|t| {
                format!(
                    "({:.2}, {:.2}, {:.2})",
                    t.position.x, t.position.y, t.position.z
                )
            }),
            ("Transform", "rotation") => world.transforms.get(entity).map(|t| {
                format!(
                    "({:.3}, {:.3}, {:.3}, {:.3})",
                    t.rotation.x, t.rotation.y, t.rotation.z, t.rotation.w
                )
            }),
            ("Transform", "scale") => world
                .transforms
                .get(entity)
                .map(|t| format!("({:.2}, {:.2}, {:.2})", t.scale.x, t.scale.y, t.scale.z)),
            ("Velocity", "linear") => world
                .velocities
                .get(entity)
                .map(|v| format!("({:.2}, {:.2}, {:.2})", v.linear.x, v.linear.y, v.linear.z)),
            ("Velocity", "angular_y") => world
                .velocities
                .get(entity)
                .map(|v| format!("{:.2}", v.angular_y)),
            ("Renderable", "meshlet_asset_id") => world
                .renderables
                .get(entity)
                .map(|r| r.meshlet_asset_id.to_string()),
            ("Renderable", "material_slot") => world
                .renderables
                .get(entity)
                .map(|r| r.material_slot.to_string()),
            ("Renderable", "cast_shadows") => world
                .renderables
                .get(entity)
                .map(|r| r.cast_shadows.to_string()),
            ("Renderable", "visible") => {
                world.renderables.get(entity).map(|r| r.visible.to_string())
            }
            _ => None,
        }
    }

    /// Builds reflection-driven Inspector property rows for `self.selected_node` (`ENT-005`, `TOOL-003`).
    #[must_use]
    pub fn inspect_selected(&self, scene: &Scene, world: &World) -> Vec<InspectedField> {
        let Some(node_id) = self.selected_node else {
            return Vec::new();
        };
        let Some(node) = scene.nodes().get(node_id as usize) else {
            return Vec::new();
        };
        let Some(entity) = node.entity else {
            return Vec::new();
        };

        let mut rows = Vec::new();
        for (_id, meta) in world.reflection.iter() {
            for f in &meta.fields {
                if let Some(value_text) =
                    Self::format_builtin_field(world, entity, meta.type_name, f.name)
                {
                    rows.push(InspectedField {
                        component: meta.type_name,
                        field: f.name,
                        kind: f.kind,
                        value_text,
                    });
                }
            }
        }
        rows
    }

    /// Scans a cooked asset directory for `.mrk` containers to populate the Asset Browser (`TOOL-003`).
    pub fn refresh_asset_browser(&mut self, cooked_dir: &Path) -> usize {
        self.assets.clear();
        let Ok(entries) = std::fs::read_dir(cooked_dir) else {
            return 0;
        };
        let mut paths: Vec<_> = entries.flatten().map(|e| e.path()).collect();
        paths.sort();

        for path in paths {
            if path.extension().and_then(|s| s.to_str()) != Some("mrk") {
                continue;
            }
            let Ok(bytes) = std::fs::read(&path) else {
                continue;
            };
            let Ok(view) = map_mrk_slice(&bytes, false) else {
                continue;
            };
            let file_name = path
                .file_name()
                .map_or_else(String::new, |n| n.to_string_lossy().into_owned());
            self.assets.push(AssetBrowserEntry {
                file_name,
                stable_id: view.header.stable_id,
                kind: view.header.kind,
                payload_bytes: view.header.payload_len,
            });
        }
        self.assets.len()
    }

    /// Enters instant Play-in-Editor (`PIE`), snapshotting `scene` and `world` in memory without
    /// reloading GPU or `.mrk` assets (`TOOL-004`).
    pub fn enter_play_in_editor(&mut self, scene: &Scene, world: &World) -> bool {
        if self.playing_in_editor {
            return false;
        }
        self.pie_checkpoint = Some(PieCheckpoint {
            scene: scene.clone(),
            world: world.capture_snapshot(),
        });
        self.playing_in_editor = true;
        true
    }

    /// Stops Play-in-Editor (`PIE`) and restores the exact pre-play `Scene` and `World` state (`TOOL-004`).
    pub fn stop_play_in_editor(&mut self, scene: &mut Scene, world: &mut World) -> bool {
        if !self.playing_in_editor {
            return false;
        }
        let Some(cp) = self.pie_checkpoint.take() else {
            return false;
        };
        *scene = cp.scene;
        world.restore_snapshot(cp.world);
        self.playing_in_editor = false;
        true
    }

    fn add_outliner_panel(ui: &mut UiTree, main_row: UiNodeId, scene: &Scene) {
        let outliner = ui.add_child(
            main_row,
            AccessRole::Panel,
            format!("HierarchyOutliner ({} nodes)", scene.nodes().len()),
            UiStyle {
                fixed_width: Some(260.0),
                ..UiStyle::default()
            },
            false,
        );
        for node in scene.nodes() {
            let _ = ui.add_child(
                outliner,
                AccessRole::Button,
                format!("#{} {}", node.id, node.name),
                UiStyle {
                    fixed_height: Some(24.0),
                    ..UiStyle::default()
                },
                true,
            );
        }
    }

    /// Builds the docked Studio retained Flexbox [`UiTree`] with `AccessKit` semantics (`TOOL-003`, `TOOL-005`).
    #[must_use]
    #[allow(clippy::too_many_lines)]
    pub fn build_dock_ui(
        &self,
        scene: &Scene,
        profiler: &Profiler,
        fg_report: Option<&FrameGraphReport>,
        viewport_w: f32,
        viewport_h: f32,
        ui_scale: f32,
    ) -> UiTree {
        let mut ui = UiTree::new(ui_scale);
        ui.set_root_style(UiStyle {
            direction: FlexDirection::Column,
            padding: 6.0,
            gap: 6.0,
            ..UiStyle::default()
        });

        let toolbar = ui.add_child(
            UiNodeId(0),
            AccessRole::Panel,
            "StudioToolbar",
            UiStyle {
                direction: FlexDirection::Row,
                fixed_height: Some(36.0),
                gap: 8.0,
                ..UiStyle::default()
            },
            false,
        );
        let pie_label = if self.playing_in_editor {
            "Stop Play-in-Editor"
        } else {
            "Play in Editor (PIE)"
        };
        let _ = ui.add_child(
            toolbar,
            AccessRole::Button,
            pie_label,
            UiStyle {
                fixed_width: Some(180.0),
                ..UiStyle::default()
            },
            true,
        );
        let _ = ui.add_child(
            toolbar,
            AccessRole::Button,
            format!(
                "Gizmo:{:?} Undo:{}",
                self.gizmo_mode,
                self.commands.undo_depth()
            ),
            UiStyle {
                fixed_width: Some(180.0),
                ..UiStyle::default()
            },
            true,
        );

        let main_row = ui.add_child(
            UiNodeId(0),
            AccessRole::Panel,
            "StudioMainWorkspace",
            UiStyle {
                direction: FlexDirection::Row,
                flex_grow: 1.0,
                gap: 6.0,
                ..UiStyle::default()
            },
            false,
        );
        Self::add_outliner_panel(&mut ui, main_row, scene);

        let _viewport = ui.add_child(
            main_row,
            AccessRole::Panel,
            format!("Viewport3D ({:?})", self.gizmo_mode),
            UiStyle {
                flex_grow: 1.0,
                ..UiStyle::default()
            },
            true,
        );

        let _inspector = ui.add_child(
            main_row,
            AccessRole::Panel,
            "ReflectionInspector",
            UiStyle {
                fixed_width: Some(300.0),
                ..UiStyle::default()
            },
            false,
        );

        let prof_summary = profiler.summary();
        let vram_saved_mib = fg_report.map_or(0, |r| {
            r.unaliased_transient_bytes
                .saturating_sub(r.aliased_transient_bytes)
                / (1024 * 1024)
        });
        let _bottom_dock = ui.add_child(
            UiNodeId(0),
            AccessRole::Panel,
            format!(
                "DiagnosticsDock (Assets: {}, Avg {:.2} ms, VRAM Aliased {} MiB)",
                self.assets.len(),
                prof_summary.avg_frame_ms,
                vram_saved_mib
            ),
            UiStyle {
                fixed_height: Some(140.0),
                ..UiStyle::default()
            },
            false,
        );

        ui.compute_layout(viewport_w, viewport_h);
        ui
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use monorok_assets::pack_mrk_container;
    use monorok_core::Vec3;
    use monorok_ecs::{Renderable, Transform, Velocity};
    use monorok_scene::SceneId;

    #[test]
    #[allow(clippy::too_many_lines)]
    fn studio_ray_picks_undo_redoes_inspects_reflection_and_restores_pie_bit_identically() {
        let mut world = World::new();
        let ent = world.spawn();
        world
            .transforms
            .insert_tracked(ent, Transform::from_xyz(0.0, 3.0, 0.0), 0);
        world
            .velocities
            .insert_tracked(ent, Velocity::from_linear(Vec3::new(1.0, 0.0, 0.0)), 0);
        world.renderables.insert_tracked(
            ent,
            Renderable {
                meshlet_asset_id: 7,
                material_slot: 2,
                cast_shadows: true,
                visible: true,
                culled: false,
            },
            0,
        );

        let mut scene = Scene::new(SceneId(1), "StudioLevel", "scenes/studio.mrk");
        let shrine = scene
            .add_child_node(
                0,
                "ObsidianShrine",
                Transform::from_xyz(0.0, 3.0, 0.0),
                Some(ent),
            )
            .unwrap();

        let mut studio = StudioEditor::new();
        studio.camera.eye = Vec3::new(0.0, 3.0, 10.0);
        studio.camera.pitch_rad = 0.0;

        // 1. Center viewport ray picks `ObsidianShrine` (`TOOL-003`).
        let picked = studio.select_by_viewport_ray(&scene, Vec2::new(0.5, 0.5), 16.0 / 9.0);
        assert_eq!(picked, Some(shrine));

        // 2. Reflection inspector surfaces Transform + Velocity + Renderable fields (`ENT-005`).
        let fields = studio.inspect_selected(&scene, &world);
        assert!(fields.len() >= 7);
        assert!(fields
            .iter()
            .any(|f| f.component == "Renderable" && f.value_text == "7"));

        // 3. Undo/Redo stack translates node and reverts cleanly (`TOOL-003`).
        let before = scene.nodes()[shrine as usize].local_transform;
        let after = Transform::from_xyz(4.0, 3.0, 0.0);
        studio
            .commands
            .execute(
                EditorCommand::SetLocalPosition {
                    node_id: shrine,
                    before,
                    after,
                },
                &mut scene,
                Some(&mut world),
            )
            .unwrap();
        assert!((world.entity(ent).unwrap().position().x - 4.0).abs() < 1e-4);

        studio.commands.undo(&mut scene, Some(&mut world)).unwrap();
        assert!(world.entity(ent).unwrap().position().x.abs() < 1e-4);
        studio.commands.redo(&mut scene, Some(&mut world)).unwrap();
        assert!((world.entity(ent).unwrap().position().x - 4.0).abs() < 1e-4);

        // 4. Instant Play-in-Editor (`PIE`) snapshots & restores bit-exact World hash (`TOOL-004`).
        let pre_pie_hash = world.state_hash();
        assert!(studio.enter_play_in_editor(&scene, &world));
        world.tick = 120;
        let spawned_temp = world.spawn();
        world
            .transforms
            .insert_tracked(spawned_temp, Transform::from_xyz(99.0, 0.0, 0.0), 120);
        assert_ne!(world.state_hash(), pre_pie_hash);

        assert!(studio.stop_play_in_editor(&mut scene, &mut world));
        assert_eq!(world.state_hash(), pre_pie_hash);
        assert_eq!(world.entity_count(), 1);

        // 5. Asset browser & Docked Flexbox UI (`TOOL-003`, `TOOL-005`).
        let temp_dir = std::env::temp_dir().join("monorok_studio_assets_test");
        let _ = std::fs::remove_dir_all(&temp_dir);
        std::fs::create_dir_all(&temp_dir).unwrap();
        let mrk = pack_mrk_container(
            AssetKind::MeshletClusterSet,
            StableId::from_path("meshes/shrine.glb"),
            &[1, 2, 3, 4],
        );
        std::fs::write(temp_dir.join("shrine.mrk"), mrk).unwrap();
        assert_eq!(studio.refresh_asset_browser(&temp_dir), 1);
        let _ = std::fs::remove_dir_all(&temp_dir);

        let prof = Profiler::new(true, 8);
        let ui = studio.build_dock_ui(&scene, &prof, None, 1920.0, 1080.0, 1.0);
        assert!(ui.export_accessibility_tree().len() >= 7);

        // 6. Interactive `Rotate` & `Scale` gizmo manipulation + `.mrks` save (`TOOL-003`).
        assert_eq!(studio.cycle_gizmo_mode(), GizmoMode::Translate);
        assert_eq!(studio.cycle_gizmo_mode(), GizmoMode::Rotate);
        assert!(studio
            .apply_gizmo_delta(&mut scene, Some(&mut world), 0.5)
            .unwrap());
        assert_eq!(studio.cycle_gizmo_mode(), GizmoMode::Scale);
        assert!(studio
            .apply_gizmo_delta(&mut scene, Some(&mut world), 0.25)
            .unwrap());
        assert!((world.transforms.get(ent).unwrap().scale.x - 1.25).abs() < 1e-4);
        studio.commands.undo(&mut scene, Some(&mut world)).unwrap();
        assert!((world.transforms.get(ent).unwrap().scale.x - 1.0).abs() < 1e-4);

        let mrks_out = std::env::temp_dir().join("monorok_studio_saved.mrks");
        assert!(studio.save_scene_to_mrks_file(&scene, &mrks_out).unwrap() > 20);
        let _ = std::fs::remove_file(&mrks_out);

        // 7. Interactive Toolbar, Outliner, and Drag Gizmo pointer handling (`TOOL-003`..`TOOL-005`).
        let gizmo_btn = ui
            .export_accessibility_tree()
            .into_iter()
            .find(|n| n.label.starts_with("Gizmo:"))
            .unwrap();
        let click_gizmo = studio.handle_pointer_frame(
            &ui,
            &mut scene,
            Some(&mut world),
            gizmo_btn.bounds.x + 10.0,
            gizmo_btn.bounds.y + 10.0,
            1920.0,
            1080.0,
            true,
            true,
            0.0,
        );
        assert!(click_gizmo.cycled_gizmo);

        let outliner_row = ui
            .export_accessibility_tree()
            .into_iter()
            .find(|n| n.label.starts_with("#1 "))
            .unwrap();
        let click_row = studio.handle_pointer_frame(
            &ui,
            &mut scene,
            Some(&mut world),
            outliner_row.bounds.x + 8.0,
            outliner_row.bounds.y + 8.0,
            1920.0,
            1080.0,
            true,
            true,
            0.0,
        );
        assert_eq!(click_row.picked_outliner_node, Some(shrine));

        let _ = studio.cycle_gizmo_mode(); // Select -> Translate
        let drag_res = studio.handle_pointer_frame(
            &ui,
            &mut scene,
            Some(&mut world),
            960.0,
            540.0,
            1920.0,
            1080.0,
            false,
            true,
            12.5,
        );
        assert!(drag_res.dragged_gizmo);
    }
}
