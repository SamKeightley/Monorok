#![forbid(unsafe_code)]
//! `monorok-studio` v2.0: Visual editor, 3D per-axis/planar gizmo ray-dragging with grid/angle
//! snapping, marquee multi-selection, editable reflection-driven Inspector, asset browser,
//! live subsystem docks, and instant Play-in-Editor (`PIE`) (`TOOL-003`..`TOOL-005`).

pub mod command_bus;
pub mod commands;
pub mod content_drawer;
pub mod inspector;
pub mod net_profiler;
pub mod pcg;
pub mod prefabs;
pub mod sequencer;
pub mod time_travel;
pub mod viewport;
pub mod whitebox;
pub mod xray_matter;

pub use command_bus::{
    MacroRecorder, StudioAction, StudioActionOutcome, StudioCommandBus, StudioMode,
};
pub use commands::{EditorCommand, EditorCommandStack};
pub use content_drawer::{ContentDrawerState, DrawerAssetEntry, DrawerAssetKind};
pub use inspector::{
    inspect_batch_selection, BatchFieldValue, BatchInspectedField, InspectorHistory,
    InspectorTarget,
};
pub use net_profiler::{
    run_dual_peer_desync_proof, CraftBudgetSnapshot, NetDesyncWitness, NetImpairmentProfile,
    NetProofReport, StudioLuauPlugin, StudioPluginRegistry,
};
pub use pcg::{PcgScatterVolume, PcgScatteredInstance, PcgSpline};
pub use prefabs::{
    load_scene_ofpe, save_scene_ofpe, PrefabAsset, PrefabInstance, PrefabNodeTemplate,
    PrefabOverride, PrefabOverrideDiffRow, PrefabPropValue, PrefabRegistry,
};
pub use sequencer::{
    AnimCurve, KeyInterp, ScalarKeyframe, SequencerFrameSample, SequencerTrack, StudioSequence,
    TrackBinding,
};
pub use time_travel::{
    commit_keep_from_play_deltas, compute_keep_from_play_diff, hash_world_transforms,
    MultiverseDivergence, MultiverseLane, MultiverseViewportSession, RecordedTickInput,
    SimulationNodeDelta, TimeTravelPieSession, TrajectoryGhostDiff,
};
pub use viewport::{
    compute_axis_ray_drag_delta, pick_gizmo_axis, EditorViewportCamera, GizmoAxis, GizmoMode,
    GizmoSnapSettings, Ray3D,
};
pub use whitebox::{WhiteBoxFace, WhiteBoxMesh};
pub use xray_matter::{
    find_si_matter_preset, SiMatterBinding, SiMatterPreset, ViewportLensMode, SI_MATTER_PRESETS,
};

use std::path::Path;

use monorok_2d::Canvas2D;
use monorok_assets::{map_mrk_slice, AssetKind};
use monorok_core::{Color, MemoryBudgetTracker, Profiler, Quat, Rect, StableId, Vec2, Vec3};
use monorok_ecs::{Entity, ReflectedFieldKind, World, WorldSnapshot};
use monorok_render::FrameGraphReport;
use monorok_rhi::Visibility64Sample;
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

/// Live subsystem telemetry surfaced in the Studio v2.0 Diagnostics & Preview Dock (`TOOL-005`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct StudioSubsystemSummary {
    pub navmesh_polys: usize,
    pub crowd_agents: usize,
    pub active_vfx_particles: usize,
    pub anim_state: String,
    pub material_nodes: usize,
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

/// Complete Monorok Studio session managing viewport picking, multi-selection, per-axis gizmos,
/// snapping, hierarchy undo/redo, editable reflection inspection, asset browsing, and `PIE`.
#[derive(Clone, Debug, Default)]
pub struct StudioEditor {
    pub camera: EditorViewportCamera,
    pub gizmo_mode: GizmoMode,
    pub active_gizmo_axis: GizmoAxis,
    pub snap: GizmoSnapSettings,
    pub selected_node: Option<u32>,
    pub selected_nodes: Vec<u32>,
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

    fn sync_single_selection(&mut self, picked: Option<u32>) {
        self.selected_node = picked;
        self.selected_nodes.clear();
        if let Some(id) = picked {
            self.selected_nodes.push(id);
        }
    }

    /// Toggles `node_id` in the multi-selection set (Shift+Click behavior) (`TOOL-003`).
    pub fn toggle_node_selection(&mut self, node_id: u32) {
        if node_id == 0 {
            return;
        }
        if let Some(pos) = self.selected_nodes.iter().position(|&n| n == node_id) {
            self.selected_nodes.remove(pos);
        } else {
            self.selected_nodes.push(node_id);
        }
        self.selected_node = self.selected_nodes.last().copied();
    }

    /// Selects all active non-root scene nodes whose screen projections lie inside `[min_uv, max_uv]`.
    pub fn select_by_marquee_rect(
        &mut self,
        scene: &Scene,
        min_uv: Vec2,
        max_uv: Vec2,
        aspect_ratio: f32,
    ) -> &[u32] {
        let lo = Vec2::new(min_uv.x.min(max_uv.x), min_uv.y.min(max_uv.y));
        let hi = Vec2::new(min_uv.x.max(max_uv.x), min_uv.y.max(max_uv.y));
        self.selected_nodes.clear();
        for node in scene.nodes().iter().skip(1) {
            if !node.active {
                continue;
            }
            if let Some(uv) = self
                .camera
                .project_world_to_uv(node.world_transform.position, aspect_ratio)
            {
                if uv.x >= lo.x && uv.x <= hi.x && uv.y >= lo.y && uv.y <= hi.y {
                    self.selected_nodes.push(node.id);
                }
            }
        }
        self.selected_node = self.selected_nodes.last().copied();
        &self.selected_nodes
    }

    /// Ray-picks a node from `scene` at normalized viewport `uv` and selects it (`TOOL-003`).
    pub fn select_by_viewport_ray(
        &mut self,
        scene: &Scene,
        uv: Vec2,
        aspect_ratio: f32,
    ) -> Option<u32> {
        let picked = self.camera.pick_scene_node(scene, uv, aspect_ratio, 0.75);
        self.sync_single_selection(picked);
        picked
    }

    /// Resolves `O(1)` GPU cursor selection directly from a `64`-bit [`Visibility64Sample`] ID buffer
    /// (`instance_id -> Entity -> Scene node`), bypassing CPU scene raycasts (`REN-002`, `TOOL-003`).
    pub fn select_by_gpu_visibility64(
        &mut self,
        scene: &Scene,
        vis_buffer: &[Visibility64Sample],
        buf_width: u32,
        buf_height: u32,
        cursor_px: (u32, u32),
        instance_entities: &[Entity],
    ) -> Option<u32> {
        if buf_width == 0
            || buf_height == 0
            || cursor_px.0 >= buf_width
            || cursor_px.1 >= buf_height
        {
            self.sync_single_selection(None);
            return None;
        }
        let sample = vis_buffer
            .get((cursor_px.1 * buf_width + cursor_px.0) as usize)
            .copied()
            .unwrap_or(Visibility64Sample::SKY_SENTINEL);
        let Some((inst_id, _prim_id, _u, _v)) = sample.unpack() else {
            self.sync_single_selection(None);
            return None;
        };
        let Some(&entity) = instance_entities.get(inst_id as usize) else {
            self.sync_single_selection(None);
            return None;
        };
        let node_id = scene
            .nodes()
            .iter()
            .skip(1)
            .find(|n| n.active && n.entity == Some(entity))
            .map(|n| n.id);
        self.sync_single_selection(node_id);
        node_id
    }

    /// Emits projected 3D viewport transform gizmos (`Translate` X/Y/Z arrows + XZ plane, `Rotate`
    /// orbit ring, `Scale` stalks + handles) and a real-time `FrameGraph` / CPU flamebar profiler
    /// HUD onto `canvas` (`TOOL-003`, `TOOL-005`).
    #[allow(clippy::too_many_lines)]
    pub fn emit_viewport_gizmo_and_profiler_hud(
        &self,
        scene: &Scene,
        profiler: &Profiler,
        fg_report: Option<&FrameGraphReport>,
        viewport_w: f32,
        viewport_h: f32,
        canvas: &mut Canvas2D,
    ) -> usize {
        let vw = viewport_w.max(64.0);
        let vh = viewport_h.max(64.0);
        let aspect = vw / vh;
        let mut primitives_drawn = 0usize;

        if let Some(node_id) = self.selected_node {
            if let Some(node) = scene.nodes().get(node_id as usize).filter(|n| n.active) {
                let origin_w = node.world_transform.position;
                if let Some(o_uv) = self.camera.project_world_to_uv(origin_w, aspect) {
                    let o_px = Vec2::new(o_uv.x * vw, o_uv.y * vh);
                    let handle_len = (self.camera.eye.distance(origin_w) * 0.14).clamp(0.5, 4.0);
                    let axes = [
                        (GizmoAxis::AxisX, Vec3::X, Color::RED),
                        (GizmoAxis::AxisY, Vec3::Y, Color::GREEN),
                        (GizmoAxis::AxisZ, Vec3::Z, Color::BLUE),
                    ];
                    for (ax_id, dir, base_col) in axes {
                        if let Some(end_uv) = self
                            .camera
                            .project_world_to_uv(origin_w + dir * handle_len, aspect)
                        {
                            let end_px = Vec2::new(end_uv.x * vw, end_uv.y * vh);
                            let col = if self.active_gizmo_axis == ax_id {
                                Color::GOLD
                            } else {
                                base_col
                            };
                            let thick = if self.active_gizmo_axis == ax_id {
                                4.0
                            } else {
                                2.5
                            };
                            canvas.line(o_px, end_px, thick, col);
                            if self.gizmo_mode == GizmoMode::Scale {
                                canvas
                                    .rect(Rect::new(end_px.x - 4.0, end_px.y - 4.0, 8.0, 8.0), col);
                            } else {
                                canvas.circle(end_px, 4.0, col);
                            }
                            primitives_drawn += 2;
                        }
                    }
                    if self.gizmo_mode == GizmoMode::Rotate {
                        canvas.circle_stroke(o_px, 34.0, 2.0, Color::GOLD);
                        primitives_drawn += 1;
                    } else if self.gizmo_mode == GizmoMode::Translate {
                        let plane_col = if self.active_gizmo_axis == GizmoAxis::PlaneXZ {
                            Color::GOLD
                        } else {
                            Color::rgba8(255, 203, 0, 140)
                        };
                        canvas.rect_stroke(
                            Rect::new(o_px.x + 6.0, o_px.y - 18.0, 12.0, 12.0),
                            1.5,
                            plane_col,
                        );
                        primitives_drawn += 1;
                    }
                }
            }
        }

        // Top-right Live FrameGraph & CPU Frame-Budget Flamebar HUD (`16.67 ms` 60 Hz budget).
        let panel_w = 248.0_f32;
        let panel_x = (vw - panel_w - 14.0).max(8.0);
        let panel_y = 48.0_f32;
        canvas.rounded_rect(
            Rect::new(panel_x, panel_y, panel_w, 86.0),
            6.0,
            Color::rgba8(14, 18, 26, 215),
        );
        let summary = profiler.summary();
        let budget_ratio = (summary.avg_frame_ms / 16.666_7).clamp(0.02, 1.0);
        let bar_col = if summary.avg_frame_ms <= 8.33 {
            Color::GREEN
        } else if summary.avg_frame_ms <= 16.67 {
            Color::GOLD
        } else {
            Color::RED
        };
        canvas.text(
            format!("CPU {:.2} MS", summary.avg_frame_ms),
            Vec2::new(panel_x + 10.0, panel_y + 8.0),
            12.0,
            Color::WHITE,
        );
        canvas.rect(
            Rect::new(
                panel_x + 10.0,
                panel_y + 26.0,
                (panel_w - 20.0) * budget_ratio,
                8.0,
            ),
            bar_col,
        );
        primitives_drawn += 3;

        if let Some(fg) = fg_report {
            let exec_n = fg.active_passes;
            let saved_kb = fg
                .unaliased_transient_bytes
                .saturating_sub(fg.aliased_transient_bytes)
                / 1024;
            canvas.text(
                format!("FG PASSES {exec_n} ALIASED {saved_kb} KB"),
                Vec2::new(panel_x + 10.0, panel_y + 42.0),
                11.0,
                Color::SKYBLUE,
            );
            let slot_w = ((panel_w - 20.0) / (exec_n.max(1) as f32)).max(4.0);
            for i in 0..exec_n.min(16) {
                canvas.rect(
                    Rect::new(
                        panel_x + 10.0 + (i as f32) * slot_w,
                        panel_y + 60.0,
                        (slot_w - 2.0).max(2.0),
                        14.0,
                    ),
                    Color::CYAN,
                );
                primitives_drawn += 1;
            }
            primitives_drawn += 1;
        }

        primitives_drawn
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

    /// Ray-picks a specific [`GizmoAxis`] (`X`, `Y`, `Z`, or `XZ` plane) on the selected node's gizmo.
    pub fn begin_gizmo_ray_pick(
        &mut self,
        scene: &Scene,
        ray: Ray3D,
        handle_length: f32,
    ) -> GizmoAxis {
        let Some(node_id) = self.selected_node else {
            self.active_gizmo_axis = GizmoAxis::None;
            return GizmoAxis::None;
        };
        let Some(node) = scene.nodes().get(node_id as usize) else {
            self.active_gizmo_axis = GizmoAxis::None;
            return GizmoAxis::None;
        };
        self.active_gizmo_axis =
            pick_gizmo_axis(ray, node.world_transform.position, handle_length, 0.22);
        self.active_gizmo_axis
    }

    /// Drags `selected_node` along `active_gizmo_axis` using world-space ray projection + optional snapping.
    ///
    /// # Errors
    /// Returns [`SceneError`] if `self.selected_node` is invalid.
    pub fn drag_gizmo_by_rays(
        &mut self,
        scene: &mut Scene,
        world: Option<&mut World>,
        prev_ray: Ray3D,
        curr_ray: Ray3D,
    ) -> Result<bool, SceneError> {
        let Some(node_id) = self.selected_node else {
            return Ok(false);
        };
        if node_id == 0
            || self.gizmo_mode == GizmoMode::Select
            || self.active_gizmo_axis == GizmoAxis::None
        {
            return Ok(false);
        }
        let before = scene
            .nodes()
            .get(node_id as usize)
            .ok_or(SceneError::NodeNotFound(node_id))?
            .local_transform;
        let world_origin = scene.nodes()[node_id as usize].world_transform.position;
        let delta_vec =
            compute_axis_ray_drag_delta(prev_ray, curr_ray, world_origin, self.active_gizmo_axis);
        if delta_vec.length_sq() < 1e-8 {
            return Ok(false);
        }

        let mut after = before;
        match self.gizmo_mode {
            GizmoMode::Select => return Ok(false),
            GizmoMode::Translate => {
                after.position = self.snap.snap_vec3_translation(before.position + delta_vec);
            }
            GizmoMode::Rotate => {
                let raw_ang = delta_vec.x + delta_vec.y + delta_vec.z;
                let ang = if self.snap.enabled {
                    GizmoSnapSettings::snap_scalar(raw_ang, self.snap.rotate_rad_step)
                } else {
                    raw_ang
                };
                let rot_axis = match self.active_gizmo_axis {
                    GizmoAxis::AxisX => Vec3::X,
                    GizmoAxis::AxisZ => Vec3::Z,
                    _ => Vec3::Y,
                };
                after.rotation =
                    (before.rotation * Quat::from_axis_angle(rot_axis, ang)).normalize();
            }
            GizmoMode::Scale => {
                let raw_s = 1.0 + (delta_vec.x + delta_vec.y + delta_vec.z);
                let factor = if self.snap.enabled {
                    GizmoSnapSettings::snap_scalar(raw_s, self.snap.scale_step).max(0.1)
                } else {
                    raw_s.max(0.1)
                };
                after.scale = (before.scale * factor).max(Vec3::splat(0.1));
            }
        }
        if after == before {
            return Ok(false);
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

    /// Applies a scalar gizmo delta (`Translate`, `Rotate`, or `Scale`) to `self.selected_node`.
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
                let axis_dir = match self.active_gizmo_axis {
                    GizmoAxis::AxisY => Vec3::Y,
                    GizmoAxis::AxisZ => Vec3::Z,
                    _ => Vec3::X,
                };
                after.position = self
                    .snap
                    .snap_vec3_translation(before.position + axis_dir * delta);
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
        let aspect = viewport_w.max(1.0) / viewport_h.max(1.0);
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
                                self.sync_single_selection(Some(nid));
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
            let ray = self.camera.screen_uv_to_world_ray(uv, aspect);
            if self.gizmo_mode != GizmoMode::Select
                && self.begin_gizmo_ray_pick(scene, ray, 1.35) != GizmoAxis::None
            {
                outcome.picked_viewport_node = self.selected_node;
                return outcome;
            }
            outcome.picked_viewport_node = self.select_by_viewport_ray(scene, uv, aspect);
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

    fn parse_vec3_tuple(text: &str) -> Option<Vec3> {
        let trimmed = text.trim().trim_start_matches('(').trim_end_matches(')');
        let mut parts = trimmed.split(',').map(|s| s.trim().parse::<f32>().ok());
        let x = parts.next()??;
        let y = parts.next()??;
        let z = parts.next()??;
        Some(Vec3::new(x, y, z))
    }

    /// Commits an inline reflection Inspector edit as an undoable [`EditorCommand`] (`TOOL-003`).
    ///
    /// # Errors
    /// Returns [`SceneError`] if `self.selected_node` does not exist.
    pub fn edit_inspected_field(
        &mut self,
        scene: &mut Scene,
        world: &mut World,
        component: &str,
        field: &str,
        new_value_text: &str,
    ) -> Result<bool, SceneError> {
        let Some(node_id) = self.selected_node else {
            return Ok(false);
        };
        let node = scene
            .nodes()
            .get(node_id as usize)
            .ok_or(SceneError::NodeNotFound(node_id))?;
        let before_tr = node.local_transform;
        let maybe_ent = node.entity;

        match (component, field) {
            ("Transform", "position") => {
                let Some(pos) = Self::parse_vec3_tuple(new_value_text) else {
                    return Ok(false);
                };
                let mut after = before_tr;
                after.position = pos;
                self.commands.execute(
                    EditorCommand::SetLocalTransform {
                        node_id,
                        before: before_tr,
                        after,
                    },
                    scene,
                    Some(world),
                )?;
                Ok(true)
            }
            ("Transform", "scale") => {
                let Some(sc) = Self::parse_vec3_tuple(new_value_text) else {
                    return Ok(false);
                };
                let mut after = before_tr;
                after.scale = sc.max(Vec3::splat(0.05));
                self.commands.execute(
                    EditorCommand::SetLocalTransform {
                        node_id,
                        before: before_tr,
                        after,
                    },
                    scene,
                    Some(world),
                )?;
                Ok(true)
            }
            ("Renderable", "material_slot") => {
                let (Some(ent), Ok(after_slot)) = (maybe_ent, new_value_text.trim().parse::<u32>())
                else {
                    return Ok(false);
                };
                let Some(before_slot) = world.renderables.get(ent).map(|r| r.material_slot) else {
                    return Ok(false);
                };
                self.commands.execute(
                    EditorCommand::SetMaterialSlot {
                        node_id,
                        before: before_slot,
                        after: after_slot,
                    },
                    scene,
                    Some(world),
                )?;
                Ok(true)
            }
            ("Velocity", "linear") => {
                let (Some(ent), Some(after_vel)) =
                    (maybe_ent, Self::parse_vec3_tuple(new_value_text))
                else {
                    return Ok(false);
                };
                let Some(before_vel) = world.velocities.get(ent).map(|v| v.linear) else {
                    return Ok(false);
                };
                self.commands.execute(
                    EditorCommand::SetLinearVelocity {
                        node_id,
                        before: before_vel,
                        after: after_vel,
                    },
                    scene,
                    Some(world),
                )?;
                Ok(true)
            }
            _ => Ok(false),
        }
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

    /// Enters instant Play-in-Editor (`PIE`), snapshotting `scene` and `world` in memory (`TOOL-004`).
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

    /// Builds the docked Studio retained Flexbox [`UiTree`] (`TOOL-003`, `TOOL-005`).
    #[must_use]
    pub fn build_dock_ui(
        &self,
        scene: &Scene,
        profiler: &Profiler,
        fg_report: Option<&FrameGraphReport>,
        viewport_w: f32,
        viewport_h: f32,
        ui_scale: f32,
    ) -> UiTree {
        self.build_dock_ui_with_subsystems(
            scene, profiler, fg_report, None, viewport_w, viewport_h, ui_scale,
        )
    }

    /// Builds the docked Studio [`UiTree`] including live NavMesh/Crowd/Anim/VFX preview docks.
    #[must_use]
    #[allow(clippy::too_many_lines, clippy::too_many_arguments)]
    pub fn build_dock_ui_with_subsystems(
        &self,
        scene: &Scene,
        profiler: &Profiler,
        fg_report: Option<&FrameGraphReport>,
        subsystems: Option<&StudioSubsystemSummary>,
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
                "Gizmo:{:?} Axis:{:?} Undo:{}",
                self.gizmo_mode,
                self.active_gizmo_axis,
                self.commands.undo_depth()
            ),
            UiStyle {
                fixed_width: Some(230.0),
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
            format!(
                "Viewport3D ({:?}, Sel:{})",
                self.gizmo_mode,
                self.selected_nodes.len()
            ),
            UiStyle {
                flex_grow: 1.0,
                ..UiStyle::default()
            },
            true,
        );

        let inspector = ui.add_child(
            main_row,
            AccessRole::Panel,
            "ReflectionInspector",
            UiStyle {
                fixed_width: Some(300.0),
                ..UiStyle::default()
            },
            false,
        );
        if let Some(sub) = subsystems {
            let _ = ui.add_child(
                inspector,
                AccessRole::Panel,
                format!(
                    "Preview: Nav:{} Crowd:{} VFX:{} Anim:{}",
                    sub.navmesh_polys, sub.crowd_agents, sub.active_vfx_particles, sub.anim_state
                ),
                UiStyle {
                    fixed_height: Some(32.0),
                    ..UiStyle::default()
                },
                false,
            );
        }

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
        let brazier = scene
            .add_child_node(
                0,
                "CitadelBrazier",
                Transform::from_xyz(2.0, 3.0, 0.0),
                None,
            )
            .unwrap();

        let mut studio = StudioEditor::new();
        studio.camera.eye = Vec3::new(0.0, 3.0, 10.0);
        studio.camera.pitch_rad = 0.0;

        // 1. Center viewport ray picks `ObsidianShrine` (`TOOL-003`).
        let picked = studio.select_by_viewport_ray(&scene, Vec2::new(0.5, 0.5), 16.0 / 9.0);
        assert_eq!(picked, Some(shrine));

        // 2. Marquee box-select captures both `ObsidianShrine` and `CitadelBrazier` (`v2.0`).
        let marquee = studio.select_by_marquee_rect(
            &scene,
            Vec2::new(0.35, 0.35),
            Vec2::new(0.75, 0.65),
            16.0 / 9.0,
        );
        assert_eq!(marquee, &[shrine, brazier]);
        studio.toggle_node_selection(brazier);
        assert_eq!(studio.selected_node, Some(shrine));

        // 3. Reflection inspector + inline editable fields with Undo/Redo (`ENT-005`).
        let fields = studio.inspect_selected(&scene, &world);
        assert!(fields.len() >= 7);
        assert!(studio
            .edit_inspected_field(&mut scene, &mut world, "Renderable", "material_slot", "9")
            .unwrap());
        assert_eq!(world.renderables.get(ent).unwrap().material_slot, 9);
        studio.commands.undo(&mut scene, Some(&mut world)).unwrap();
        assert_eq!(world.renderables.get(ent).unwrap().material_slot, 2);

        // 4. 3D per-axis gizmo ray-picking & snapped ray-drag along `+Y` (`v2.0`).
        studio.gizmo_mode = GizmoMode::Translate;
        studio.snap.enabled = true;
        studio.snap.translate_step = 0.5;
        let ray_y = Ray3D {
            origin: Vec3::new(0.05, 3.8, 10.0),
            direction: Vec3::NEG_Z,
        };
        assert_eq!(
            studio.begin_gizmo_ray_pick(&scene, ray_y, 1.5),
            GizmoAxis::AxisY
        );
        let ray_y_up = Ray3D {
            origin: Vec3::new(0.05, 4.92, 10.0),
            direction: Vec3::NEG_Z,
        };
        assert!(studio
            .drag_gizmo_by_rays(&mut scene, Some(&mut world), ray_y, ray_y_up)
            .unwrap());
        // `4.92 - 3.80 = 1.12` -> snaps cleanly to `1.0` (`3.0 + 1.0 = 4.0`)!
        assert!((world.entity(ent).unwrap().position().y - 4.0).abs() < 1e-4);
        studio.commands.undo(&mut scene, Some(&mut world)).unwrap();
        assert!((world.entity(ent).unwrap().position().y - 3.0).abs() < 1e-4);
        studio.snap.enabled = false;
        studio.active_gizmo_axis = GizmoAxis::None;

        // 5. Instant Play-in-Editor (`PIE`) snapshots & restores bit-exact World hash (`TOOL-004`).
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

        // 6. Asset browser & Docked Flexbox UI with subsystem preview dock (`TOOL-003`, `TOOL-005`).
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
        let sub = StudioSubsystemSummary {
            navmesh_polys: 50,
            crowd_agents: 8,
            active_vfx_particles: 32,
            anim_state: "PatrolRun".to_string(),
            material_nodes: 6,
        };
        let ui = studio.build_dock_ui_with_subsystems(
            &scene,
            &prof,
            None,
            Some(&sub),
            1920.0,
            1080.0,
            1.0,
        );
        assert!(ui.export_accessibility_tree().len() >= 8);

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
        studio.gizmo_mode = GizmoMode::Translate;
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

        // 8. GPU `Visibility64Sample` cursor ID picking + `Canvas2D` 3D gizmos & profiler flamebars!
        let mut vis_buf = vec![Visibility64Sample::SKY_SENTINEL; 16 * 9];
        vis_buf[4 * 16 + 8] = Visibility64Sample::pack(0, 12, 0.25, 0.5);
        assert_eq!(
            studio.select_by_gpu_visibility64(&scene, &vis_buf, 16, 9, (8, 4), &[ent]),
            Some(shrine)
        );
        let mut gizmo_canvas = Canvas2D::new();
        let drawn = studio.emit_viewport_gizmo_and_profiler_hud(
            &scene,
            &prof,
            None,
            1280.0,
            720.0,
            &mut gizmo_canvas,
        );
        assert!(drawn >= 8);
        assert!(!gizmo_canvas.is_empty());
    }
}
