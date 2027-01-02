//! Monorok Immediate-Mode Game Creator Studio (`CreatorEditor`) built atop
//! [`monorok_ui::ImmediateUi`] and [`crate::EngineContext`] (`UI-002`, `TOOL-009`).
//!
//! Launch directly via:
//! - `cargo run --release -p monorok-cli -- editor`
//! - `cargo run --release -p monorok-examples --example monorok_ui_game_editor`

pub mod gizmo_modal;
pub mod model;
pub mod pie_runtime;
pub mod studio_docks;
pub mod vnext_overlays;

mod actions;
mod panels;
mod scene_ops;
#[cfg(test)]
mod tests;
pub use gizmo_modal::{ActiveGizmoTool, EditorOrbitCamera, ModalTransformOp, TransformAxisLock};
pub use model::{
    expand_with_descendants, export_editor_scene_mrks, import_editor_scene_mrks,
    would_create_parent_cycle, EditorMeshBank, EditorObject, EditorUndoStack, GameplayRole,
    ImportedEditorNode, LuauBehaviorKind, MaterialPreset, MeshPrimitiveKind, MATERIAL_PRESETS,
};
pub use pie_runtime::PlayInEditorSession;
pub use studio_docks::{
    draw_trajectory_preview_ribbon, SculptBrushKind, SculptTerrainState, StudioAssetShelf,
    StudioNodeGraphModel,
};
pub use vnext_overlays::{
    apply_si_swatch_to_object, draw_studio_vnext_overlays, CreatorLensMode, PendingPlayDiff,
    PlayDiffDecision, SiSwatch, StudioVNextState, VNextOverlayActions, SI_SWATCHES,
};

use std::path::PathBuf;

use monorok_core::{Color, Rect, Vec2, Vec3};
use monorok_input::{KeyCode, MouseButton};
use monorok_scene::{
    CryogenicSurfaceGlazing, SubstrateThermalBacking, SynopticWeatherFrontContinuum,
};
use monorok_ui::{AreaSplitLayout, ImmediateUi, UiLayer};

use crate::{EngineContext, Game};

/// Operator IDs shared across Toolbar buttons, Hotkeys, `Shift+A` Pie Menu, and `F3` Command Palette.
pub(super) const CMD_ADD_PLATFORM: usize = 1;
pub(super) const CMD_ADD_CRATE: usize = 2;
pub(super) const CMD_ADD_SPHERE: usize = 3;
pub(super) const CMD_ADD_PILLAR: usize = 4;
pub(super) const CMD_ADD_BOUNCER: usize = 5;
pub(super) const CMD_ADD_GOAL_ORB: usize = 6;
pub(super) const CMD_ADD_POINT_LIGHT: usize = 7;
pub(super) const CMD_ADD_SPAWN: usize = 8;
pub(super) const CMD_TOGGLE_PIE: usize = 9;
pub(super) const CMD_DUPLICATE: usize = 10;
pub(super) const CMD_DELETE: usize = 11;
pub(super) const CMD_FRAME_SELECTED: usize = 12;
pub(super) const CMD_SAVE_SCENE: usize = 13;
pub(super) const CMD_NEW_EMPTY_SCENE: usize = 14;
pub(super) const CMD_MAXIMIZE_VIEWPORT: usize = 15;
pub(super) const CMD_UNDO: usize = 16;
pub(super) const CMD_REDO: usize = 17;
pub(super) const CMD_PARENT_SELECTION: usize = 18;
pub(super) const CMD_CLEAR_PARENT: usize = 19;
pub(super) const CMD_LOAD_SCENE: usize = 20;
pub(super) const CMD_TOGGLE_SCULPT: usize = 21;

/// Monorok Immediate-Mode Game Creator Studio (`TOOL-009`).
#[derive(Debug)]
pub struct CreatorEditor {
    pub ui: ImmediateUi,
    pub layout: AreaSplitLayout,
    pub camera: EditorOrbitCamera,
    pub meshes: EditorMeshBank,
    pub objects: Vec<EditorObject>,
    pub selected_uid: Option<u64>,
    pub multi_selected: Vec<u64>,
    pub marquee_start: Option<Vec2>,
    pub next_uid: u64,
    pub gizmo_tool: ActiveGizmoTool,
    pub snap_enabled: bool,
    pub modal_op: Option<ModalTransformOp>,
    pub undo: EditorUndoStack,
    pub pie_session: Option<PlayInEditorSession>,
    pub outliner_filter: String,
    pub pie_menu_center: Option<Vec2>,
    pub palette_open: bool,
    pub palette_query: String,
    pub palette_sel: usize,
    pub scene_save_path: PathBuf,
    pub bottom_dock_tab: usize,
    pub sculpt: SculptTerrainState,
    pub node_graph: StudioNodeGraphModel,
    pub asset_shelf: StudioAssetShelf,
    pub weather_continuum: SynopticWeatherFrontContinuum,
    pub surface_glazing: CryogenicSurfaceGlazing,
    pub vnext: StudioVNextState,
    pub sun_azimuth_deg: f32,
    pub sun_elevation_deg: f32,
    pub weather_idx: usize,
    pub art_style_idx: usize,
    pub editor_clock_sec: f32,
    pub fps_smooth: f32,
}

impl Game for CreatorEditor {
    fn setup(ctx: &mut EngineContext) -> Self {
        let meshes = EditorMeshBank::register_all(ctx);
        let sculpt = SculptTerrainState::initialize(ctx);
        let layout = AreaSplitLayout {
            bottom_height: 148.0,
            ..AreaSplitLayout::default()
        };
        let mut editor = Self {
            ui: ImmediateUi::new(),
            layout,
            camera: EditorOrbitCamera::default(),
            meshes,
            objects: Vec::new(),
            selected_uid: None,
            multi_selected: Vec::new(),
            marquee_start: None,
            next_uid: 1,
            gizmo_tool: ActiveGizmoTool::Move,
            snap_enabled: false,
            modal_op: None,
            undo: EditorUndoStack::default(),
            pie_session: None,
            outliner_filter: String::new(),
            pie_menu_center: None,
            palette_open: false,
            palette_query: String::new(),
            palette_sel: 0,
            scene_save_path: PathBuf::from("scenes/creator_playground.mrks"),
            bottom_dock_tab: 0,
            sculpt,
            node_graph: StudioNodeGraphModel::default(),
            asset_shelf: StudioAssetShelf::default(),
            weather_continuum: SynopticWeatherFrontContinuum::default(),
            surface_glazing: CryogenicSurfaceGlazing::new(
                SubstrateThermalBacking::ElevatedBridgeDeck,
                0.0,
            ),
            vnext: StudioVNextState::default(),
            sun_azimuth_deg: 42.0,
            sun_elevation_deg: 34.0,
            weather_idx: 0,
            art_style_idx: 0,
            editor_clock_sec: 0.0,
            fps_smooth: 60.0,
        };
        editor.build_starter_courtyard(ctx);
        editor.apply_atmosphere(ctx);
        ctx.environment.camera_eye = editor.camera.eye();
        ctx.environment.camera_target = editor.camera.focus;
        editor
    }

    #[allow(clippy::too_many_lines)]
    fn update(&mut self, ctx: &mut EngineContext, dt: f32) {
        let inst_fps = (1.0 / dt.max(0.001)).clamp(1.0, 240.0);
        self.fps_smooth += (inst_fps - self.fps_smooth) * 0.1;
        self.editor_clock_sec += dt.min(0.05);

        self.ui.begin_frame(ctx.ui_input(dt));
        let rects = self.layout.evaluate_and_interact(&mut self.ui);
        let center_drop = Vec3::new(self.camera.focus.x, 0.0, self.camera.focus.z);

        self.draw_top_bar(ctx, rects.top_bar, center_drop);
        if self.pie_session.is_none() {
            if let Some(lp) = rects.left_panel {
                self.draw_left_outliner(ctx, lp);
            }
            if let Some(rp) = rects.right_panel {
                self.draw_right_inspector(ctx, rp);
            }
            if let Some(bs) = rects.bottom_shelf {
                self.draw_bottom_shelf(ctx, bs, center_drop);
            }
        }
        self.draw_overlays_and_status(ctx, rects, center_drop);
        let vnext_actions = draw_studio_vnext_overlays(
            &mut self.ui,
            rects.viewport,
            &mut self.vnext,
            self.pie_session.is_some(),
            self.fps_smooth,
        );
        if let Some(preset) = vnext_actions.apply_preset {
            self.layout.apply_preset(preset);
            self.ui.push_toast(
                format!("Workspace Preset -> {}", preset.label()),
                self.ui.theme.accent_blue_sky,
            );
        }
        if let Some(sw_idx) = vnext_actions.apply_si_swatch {
            if let (Some(sw), Some(sel_uid)) = (SI_SWATCHES.get(sw_idx), self.selected_uid) {
                let before = self.objects.clone();
                if let Some(obj) = self.objects.iter_mut().find(|o| o.uid == sel_uid) {
                    apply_si_swatch_to_object(obj, sw);
                    obj.sync_to_engine(ctx);
                    let mass = obj.mass_kg;
                    self.undo
                        .record_discrete("Apply SI-Matter", &before, Some(sel_uid));
                    self.ui.push_toast(
                        format!("SI-Matter {} -> {:.1} kg derived", sw.label, mass),
                        self.ui.theme.accent_blue_sky,
                    );
                }
            }
        }
        match vnext_actions.play_diff_decision {
            Some(PlayDiffDecision::Keep) => {
                if let Some(diff) = self.vnext.pending_play_diff.take() {
                    let before = self.objects.clone();
                    let count = diff.moved_uids.len();
                    for (uid, new_pos) in diff.moved_uids {
                        if let Some(obj) = self.objects.iter_mut().find(|o| o.uid == uid) {
                            obj.position = new_pos;
                            obj.sync_to_engine(ctx);
                        }
                    }
                    self.undo
                        .record_discrete("Keep From Play", &before, self.selected_uid);
                    self.ui.push_toast(
                        format!("Committed {count} simulated transform(s) to Scene!"),
                        self.ui.theme.accent_teal,
                    );
                }
            }
            Some(PlayDiffDecision::Discard) => {
                self.vnext.pending_play_diff = None;
            }
            None => {}
        }
        if vnext_actions.spawn_pcg_ring && self.pie_session.is_none() {
            let before = self.objects.clone();
            let radius = 5.4_f32;
            for i in 0..6usize {
                let ang = (i as f32 / 6.0) * std::f32::consts::TAU;
                let pos = Vec3::new(ang.cos() * radius, 0.9, ang.sin() * radius);
                let _ = self.spawn_editor_object(
                    ctx,
                    format!("PCG_Pillar_{}", i + 1),
                    MeshPrimitiveKind::Cylinder,
                    GameplayRole::StaticCollider,
                    pos,
                    Vec3::new(0.65, 1.8, 0.65),
                    [0.24, 0.36, 0.48],
                    0.18,
                    0.34,
                );
            }
            self.undo
                .record_discrete("PCG Pillar Ring", &before, self.selected_uid);
            self.ui.push_toast(
                "PCG Generated Deterministic 6-Pillar Courtyard Ring!",
                self.ui.theme.accent_gold,
            );
        }
        self.handle_shortcuts(ctx, rects.viewport);

        let ui_wants_ptr = self.ui.wants_pointer();
        if let Some(ref mut pie) = self.pie_session {
            let force_step = !self.ui.wants_keyboard() && ctx.key_just_pressed(KeyCode::F7);
            pie.step(ctx, &mut self.ui, ui_wants_ptr, dt, force_step);
        } else if self.sculpt.enabled {
            // 3D Terrain Sculpting Mode:
            let sel_ref = self
                .selected_uid
                .and_then(|id| self.objects.iter().find(|o| o.uid == id));
            let _ = gizmo_modal::draw_viewport_gizmos_and_compass(
                ctx,
                &mut self.ui,
                rects.viewport,
                &self.objects,
                sel_ref,
                &self.multi_selected,
                None,
                &mut self.camera,
            );
            if !ui_wants_ptr {
                if let Some(hit_w) = gizmo_modal::intersect_ground_smooth(ctx, ctx.mouse_pos()) {
                    self.sculpt.draw_brush_ring(ctx, &mut self.ui, hit_w);
                    if ctx.is_mouse_down(MouseButton::Left) && !ctx.is_key_down(KeyCode::AltLeft) {
                        let invert = ctx.is_key_down(KeyCode::ShiftLeft)
                            || ctx.is_key_down(KeyCode::ShiftRight);
                        self.sculpt.apply_brush_stroke(
                            ctx,
                            Vec2::new(hit_w.x, hit_w.z),
                            invert,
                            dt,
                        );
                    }
                }
            }
            self.camera
                .step_and_apply(ctx, rects.viewport, ui_wants_ptr, false, dt);
        } else {
            // Object Authoring Mode: Trajectory Ribbon, Gizmos, Modal G/R/S, Click-Pick & Box Marquee:
            if let Some(sel_obj) = self
                .selected_uid
                .and_then(|id| self.objects.iter().find(|o| o.uid == id))
            {
                draw_trajectory_preview_ribbon(
                    ctx,
                    &mut self.ui,
                    rects.viewport,
                    sel_obj,
                    self.editor_clock_sec,
                );
            }

            let sel_ref = self
                .selected_uid
                .and_then(|id| self.objects.iter().find(|o| o.uid == id));
            let clicked_axis = gizmo_modal::draw_viewport_gizmos_and_compass(
                ctx,
                &mut self.ui,
                rects.viewport,
                &self.objects,
                sel_ref,
                &self.multi_selected,
                self.modal_op.as_ref(),
                &mut self.camera,
            );
            if let Some(axis) = clicked_axis {
                self.begin_modal_op(ctx, self.gizmo_tool, axis, true);
            } else if let Some(toast) = gizmo_modal::step_modal_transform(
                ctx,
                &mut self.modal_op,
                &mut self.objects,
                &mut self.undo,
                self.snap_enabled,
            ) {
                self.ui.push_toast(toast, self.ui.theme.accent_gold);
            } else if !ui_wants_ptr
                && self.pie_menu_center.is_none()
                && !self.palette_open
                && !ctx.is_key_down(KeyCode::AltLeft)
            {
                let cursor = ctx.mouse_pos();
                let shift =
                    ctx.is_key_down(KeyCode::ShiftLeft) || ctx.is_key_down(KeyCode::ShiftRight);
                if ctx.mouse_just_pressed(MouseButton::Left) {
                    if let Some(hit_uid) =
                        gizmo_modal::pick_object_at_screen(ctx, &self.objects, cursor)
                    {
                        if shift {
                            if let Some(p) = self.multi_selected.iter().position(|&x| x == hit_uid)
                            {
                                self.multi_selected.remove(p);
                            } else {
                                self.multi_selected.push(hit_uid);
                            }
                            self.selected_uid = Some(hit_uid);
                        } else {
                            self.selected_uid = Some(hit_uid);
                            self.multi_selected = vec![hit_uid];
                        }
                    } else {
                        self.marquee_start = Some(cursor);
                    }
                }
            }

            // Active Box-Select Marquee Drag & Release:
            if let Some(start) = self.marquee_start {
                let cur = ctx.mouse_pos();
                let x0 = start.x.min(cur.x);
                let y0 = start.y.min(cur.y);
                let mr = Rect::new(x0, y0, (start.x - cur.x).abs(), (start.y - cur.y).abs());
                if mr.width > 4.0 || mr.height > 4.0 {
                    self.ui
                        .draw_rect(UiLayer::Overlay, mr, 3.0, Color::rgba8(56, 189, 168, 42));
                    self.ui.draw_rect_stroke(
                        UiLayer::Overlay,
                        mr,
                        3.0,
                        1.3,
                        self.ui.theme.accent_teal,
                    );
                }
                if !ctx.is_mouse_down(MouseButton::Left) {
                    if mr.width > 6.0 && mr.height > 6.0 {
                        let boxed = gizmo_modal::pick_objects_in_marquee(ctx, &self.objects, mr);
                        self.selected_uid = boxed.last().copied();
                        self.multi_selected = boxed;
                    } else {
                        self.selected_uid = None;
                        self.multi_selected.clear();
                    }
                    self.marquee_start = None;
                }
            }

            self.camera.step_and_apply(
                ctx,
                rects.viewport,
                ui_wants_ptr,
                self.modal_op.is_some() || self.marquee_start.is_some(),
                dt,
            );
        }

        self.ui.end_frame(&mut ctx.canvas_2d);
    }
}
