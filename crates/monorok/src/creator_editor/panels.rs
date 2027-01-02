use monorok_core::{Color, Rect, Vec2, Vec3};
use monorok_sim::MarshallPalmerRainSpectrum;
use monorok_ui::{CommandPaletteEntry, PieSlice, StatusHint, UiLayer, WorkspaceRects};

use crate::EngineContext;

use super::{
    expand_with_descendants, gizmo_modal, ActiveGizmoTool, CreatorEditor, GameplayRole,
    LuauBehaviorKind, SculptBrushKind, StudioAssetShelf, CMD_ADD_BOUNCER, CMD_ADD_CRATE,
    CMD_ADD_GOAL_ORB, CMD_ADD_PILLAR, CMD_ADD_PLATFORM, CMD_ADD_POINT_LIGHT, CMD_ADD_SPAWN,
    CMD_ADD_SPHERE, CMD_CLEAR_PARENT, CMD_DELETE, CMD_DUPLICATE, CMD_FRAME_SELECTED,
    CMD_LOAD_SCENE, CMD_MAXIMIZE_VIEWPORT, CMD_NEW_EMPTY_SCENE, CMD_PARENT_SELECTION,
    CMD_SAVE_SCENE, CMD_TOGGLE_PIE, CMD_TOGGLE_SCULPT, MATERIAL_PRESETS,
};

impl CreatorEditor {
    #[allow(clippy::too_many_lines)]
    pub(super) fn draw_top_bar(&mut self, ctx: &mut EngineContext, bar: Rect, center_drop: Vec3) {
        self.ui.push_id("##top_bar");
        self.ui
            .draw_rect(UiLayer::Panel, bar, 0.0, self.ui.theme.bg_header);
        self.ui.draw_line(
            UiLayer::Panel,
            Vec2::new(bar.x, bar.y + bar.height),
            Vec2::new(bar.x + bar.width, bar.y + bar.height),
            1.0,
            self.ui.theme.border_subtle,
        );

        let y = bar.y + 5.0;
        let h = bar.height - 10.0;
        self.ui.draw_rect(
            UiLayer::Panel,
            Rect::new(10.0, y + 3.0, 6.0, h - 6.0),
            3.0,
            self.ui.theme.accent_ember,
        );
        self.ui.draw_text_clipped(
            UiLayer::Panel,
            "MONOROK STUDIO",
            Vec2::new(22.0, y + 6.5),
            12.5,
            self.ui.theme.text_primary,
            138.0,
        );

        // Mode switcher (`Object | Sculpt` — `Tab` toggles!):
        let mut mode_idx = usize::from(self.sculpt.enabled);
        if self.ui.segmented_pills_in_rect(
            Rect::new(152.0, y, 122.0, h),
            "##mode_strip",
            &["Object", "Sculpt"],
            &mut mode_idx,
        ) {
            let want_sculpt = mode_idx == 1;
            if want_sculpt != self.sculpt.enabled {
                self.execute_command(ctx, CMD_TOGGLE_SCULPT, center_drop);
            }
        }

        if self.ui.button_in_rect(
            Rect::new(280.0, y, 98.0, h),
            "+ Add (Shift+A)",
            Some(self.ui.theme.accent_ember),
            false,
        ) {
            self.pie_menu_center = Some(Vec2::new(bar.width * 0.5, bar.height + 170.0));
        }
        if self.ui.button_in_rect(
            Rect::new(384.0, y, 92.0, h),
            "Search (F3)",
            None,
            self.palette_open,
        ) {
            self.palette_open = !self.palette_open;
            self.palette_query.clear();
        }
        if self
            .ui
            .button_in_rect(Rect::new(482.0, y, 78.0, h), "Save .mrks", None, false)
        {
            self.execute_command(ctx, CMD_SAVE_SCENE, center_drop);
        }

        // Center Gizmo or Sculpt Brush Strip:
        let mid_x = (bar.width * 0.5 - 125.0).max(568.0);
        if self.sculpt.enabled {
            let mut b_idx = self.sculpt.brush as usize;
            if self.ui.segmented_pills_in_rect(
                Rect::new(mid_x, y, 256.0, h),
                "##sculpt_strip",
                &SculptBrushKind::LABELS,
                &mut b_idx,
            ) {
                self.sculpt.brush = SculptBrushKind::from_idx(b_idx);
            }
        } else {
            let mut tool_idx = self.gizmo_tool as usize;
            if self.ui.segmented_pills_in_rect(
                Rect::new(mid_x, y, 196.0, h),
                "##gizmo_strip",
                &["Move (G)", "Rotate (R)", "Scale (S)"],
                &mut tool_idx,
            ) {
                self.gizmo_tool = match tool_idx {
                    1 => ActiveGizmoTool::Rotate,
                    2 => ActiveGizmoTool::Scale,
                    _ => ActiveGizmoTool::Move,
                };
            }
            if self.ui.button_in_rect(
                Rect::new(mid_x + 202.0, y, 56.0, h),
                "Snap",
                None,
                self.snap_enabled,
            ) {
                self.snap_enabled = !self.snap_enabled;
            }
        }

        // Right-Side Play-In-Editor (`PIE`) Transport Controls:
        let rx = (bar.width - 310.0).max(mid_x + 266.0);
        if let Some(ref mut pie) = self.pie_session {
            let pause_lbl = if pie.paused {
                "Resume (F6)"
            } else {
                "Pause (F6)"
            };
            if self.ui.button_in_rect(
                Rect::new(rx - 76.0, y, 88.0, h),
                pause_lbl,
                Some(self.ui.theme.accent_gold),
                pie.paused,
            ) {
                pie.paused = !pie.paused;
            }
            if self.ui.button_in_rect(
                Rect::new(rx + 18.0, y, 128.0, h),
                "Stop PIE (Esc)",
                Some(Color::RED),
                true,
            ) {
                self.execute_command(ctx, CMD_TOGGLE_PIE, center_drop);
            }
            let total_goals = self
                .objects
                .iter()
                .filter(|o| o.visible && o.role == GameplayRole::GoalOrb)
                .count();
            if let Some(ref p) = self.pie_session {
                let score = format!("Orbs {}/{}", p.collected_count, total_goals);
                self.ui.draw_text_clipped(
                    UiLayer::Panel,
                    &score,
                    Vec2::new(rx + 154.0, y + 6.5),
                    12.0,
                    self.ui.theme.accent_gold,
                    80.0,
                );
            }
        } else if self.ui.button_in_rect(
            Rect::new(rx + 10.0, y, 140.0, h),
            "Play Game (F5)",
            Some(self.ui.theme.accent_teal),
            false,
        ) {
            self.execute_command(ctx, CMD_TOGGLE_PIE, center_drop);
        }

        if self.ui.button_in_rect(
            Rect::new(bar.width - 78.0, y, 68.0, h),
            if self.layout.viewport_maximized {
                "Panels"
            } else {
                "Full VP"
            },
            None,
            self.layout.viewport_maximized,
        ) {
            self.layout.toggle_maximize_viewport();
        }
        self.ui.pop_id();
    }

    #[allow(clippy::too_many_lines)]
    pub(super) fn draw_left_outliner(&mut self, ctx: &mut EngineContext, rect: Rect) {
        self.ui
            .begin_panel(rect, "Outliner & Weather Lab", self.ui.theme.accent_gold);
        let _ = self.ui.text_input(
            "##filter",
            "Filter scene objects...",
            &mut self.outliner_filter,
        );

        let q = self.outliner_filter.trim().to_ascii_lowercase();
        let shift = self.ui.input().shift;
        let rows: Vec<(u64, Option<u64>, String, GameplayRole)> = self
            .objects
            .iter()
            .filter(|o| q.is_empty() || o.name.to_ascii_lowercase().contains(&q))
            .map(|o| (o.uid, o.parent_uid, o.name.clone(), o.role))
            .collect();

        for (uid, parent_uid, name, role) in rows {
            let display_name = if parent_uid.is_some() {
                format!("  +- {name}")
            } else {
                name
            };
            let is_sel = self.selected_uid == Some(uid) || self.multi_selected.contains(&uid);
            if self.ui.selectable_row(
                &format!("##row_{uid}"),
                role.badge_color(),
                &display_name,
                role.short_label(),
                is_sel,
            ) {
                if shift {
                    if let Some(pos) = self.multi_selected.iter().position(|&x| x == uid) {
                        self.multi_selected.remove(pos);
                    } else {
                        self.multi_selected.push(uid);
                    }
                    self.selected_uid = Some(uid);
                } else {
                    self.selected_uid = Some(uid);
                    self.multi_selected = vec![uid];
                }
            }
        }

        self.ui.add_space(3.0);
        self.ui.separator();
        if self.ui.button("Parent Selected (Ctrl+P)") {
            self.execute_command(ctx, CMD_PARENT_SELECTION, Vec3::ZERO);
        }
        if self.ui.button("Clear Parent (Alt+P)") {
            self.execute_command(ctx, CMD_CLEAR_PARENT, Vec3::ZERO);
        }
        if self.ui.button("Duplicate (Shift+D)") {
            self.execute_command(ctx, CMD_DUPLICATE, Vec3::ZERO);
        }

        if self.sculpt.enabled && self.ui.collapsing_header("Terrain Sculpt Brush", true) {
            let _ = self.ui.drag_f32(
                "Radius",
                &mut self.sculpt.brush_radius_m,
                0.05,
                0.5,
                7.5,
                2,
                "m",
                2.4,
            );
            let _ = self.ui.drag_f32(
                "Strength",
                &mut self.sculpt.brush_strength,
                0.05,
                0.2,
                8.0,
                2,
                "",
                2.2,
            );
        }

        self.ui.add_space(3.0);
        if self
            .ui
            .collapsing_header("Synoptic Weather Continuum (#70-#73)", true)
        {
            let mut atmo_changed = false;
            atmo_changed |= self
                .ui
                .drag_f32(
                    "Sun Azimuth",
                    &mut self.sun_azimuth_deg,
                    0.6,
                    -180.0,
                    180.0,
                    0,
                    "deg",
                    42.0,
                )
                .changed;
            atmo_changed |= self
                .ui
                .drag_f32(
                    "Sun Elev",
                    &mut self.sun_elevation_deg,
                    0.4,
                    4.0,
                    86.0,
                    0,
                    "deg",
                    34.0,
                )
                .changed;
            atmo_changed |= self.ui.segmented_pills(
                "##weather",
                &["Fair", "Humid", "Squall", "Freeze"],
                &mut self.weather_idx,
            );
            atmo_changed |= self.ui.segmented_pills(
                "##style",
                &["PBR", "Paint", "Cel", "Retro"],
                &mut self.art_style_idx,
            );
            if atmo_changed {
                self.apply_atmosphere(ctx);
            }

            let wx = self.weather_continuum.evaluate();
            let rain_spec = MarshallPalmerRainSpectrum {
                rain_rate_mm_hr: wx.precipitation_rate_mm_hr,
                wind_velocity_mps: wx.wind_velocity_mps,
                ..MarshallPalmerRainSpectrum::default()
            }
            .evaluate();
            let glaze = self.surface_glazing.evaluate();
            self.ui
                .key_value_row("Barometer", &format!("{:.0} hPa", wx.pressure_pa * 0.01));
            self.ui.key_value_row(
                "LCL Cloud",
                &format!("{:.0} m", wx.cloudbase_lcl_altitude_m),
            );
            self.ui
                .key_value_row("Wet-Bulb", &format!("{:.1} C", wx.wet_bulb_kelvin - 273.15));
            self.ui.key_value_row(
                "Visibility",
                &format!("{:.0} m", rain_spec.meteorological_visibility_m),
            );
            self.ui.key_value_row(
                "Friction mu",
                &format!(
                    "{:.2}{}",
                    glaze.effective_friction_mu,
                    if glaze.glazed_black_ice_mm > 0.2 {
                        " (ICE!)"
                    } else {
                        ""
                    }
                ),
            );
        }
        self.ui.end_panel();
    }

    #[allow(clippy::too_many_lines)]
    pub(super) fn draw_right_inspector(&mut self, ctx: &mut EngineContext, rect: Rect) {
        self.ui
            .begin_panel(rect, "Properties Inspector", self.ui.theme.accent_ember);

        let Some(sel_uid) = self.selected_uid else {
            self.ui
                .muted_label("Click or Box-Select objects in Viewport");
            self.ui.muted_label("or Outliner to inspect & scrub live.");
            self.ui.end_panel();
            return;
        };
        let Some(idx) = self.objects.iter().position(|o| o.uid == sel_uid) else {
            self.ui.end_panel();
            return;
        };

        if self.multi_selected.len() > 1 {
            self.ui.muted_label(&format!(
                "Multi-Selection: {} objects (G/R/S transforms all)",
                self.multi_selected.len()
            ));
        }

        let snapshot_before = self.objects.clone();
        let mut obj = self.objects[idx].clone();
        let mut any_changed = false;
        let mut drag_started = false;
        let mut drag_released = false;

        any_changed |= self
            .ui
            .text_input("##obj_name", "Object Name", &mut obj.name);
        any_changed |= self
            .ui
            .checkbox("Visible in Viewport & Game", &mut obj.visible);

        if self.ui.collapsing_header("Transform (Math Ready)", true) {
            let rp = self
                .ui
                .drag_vec3_xyz("Position (m)", &mut obj.position, 0.03, Vec3::ZERO);
            let rr =
                self.ui
                    .drag_vec3_xyz("Rotation (deg)", &mut obj.rotation_deg, 0.5, Vec3::ZERO);
            let rs = self
                .ui
                .drag_vec3_xyz("Scale (m)", &mut obj.scale, 0.02, Vec3::ONE);
            for r in [rp, rr, rs] {
                any_changed |= r.changed;
                drag_started |= r.drag_started;
                drag_released |= r.drag_released;
            }
        }

        if self.ui.collapsing_header("Gameplay Role & Physics", true) {
            if obj.role != GameplayRole::PointLightNode {
                let mut role_idx = GameplayRole::ALL
                    .iter()
                    .position(|&r| r == obj.role)
                    .unwrap_or(0);
                if self.ui.segmented_pills(
                    "##role_seg",
                    &["Static", "Dynamic", "Bounce", "Goal", "Spawn"],
                    &mut role_idx,
                ) {
                    obj.role = GameplayRole::ALL[role_idx];
                    any_changed = true;
                    drag_started = true;
                    drag_released = true;
                }
            }
            if obj.role == GameplayRole::DynamicRigidBody {
                let rm = self
                    .ui
                    .drag_f32("Mass", &mut obj.mass_kg, 0.2, 0.5, 500.0, 1, "kg", 12.0);
                let rb = self.ui.drag_f32(
                    "Bounciness",
                    &mut obj.bounciness,
                    0.01,
                    0.0,
                    0.35,
                    2,
                    "",
                    0.06,
                );
                any_changed |= rm.changed || rb.changed;
                drag_started |= rm.drag_started || rb.drag_started;
                drag_released |= rm.drag_released || rb.drag_released;
            }
        }

        if self
            .ui
            .collapsing_header("Luau Behavior & Trajectory", true)
        {
            let mut b_idx = obj.behavior as usize;
            if self.ui.segmented_pills(
                "##beh_pills",
                &["None", "Hover", "Patrol", "Orbit", "Spin"],
                &mut b_idx,
            ) {
                obj.behavior = LuauBehaviorKind::ALL[b_idx.min(4)];
                any_changed = true;
                drag_started = true;
                drag_released = true;
            }
            if obj.behavior != LuauBehaviorKind::None {
                let rs = self.ui.drag_f32(
                    "Speed",
                    &mut obj.behavior_speed,
                    0.02,
                    0.1,
                    8.0,
                    2,
                    "x",
                    1.0,
                );
                let ra = self.ui.drag_f32(
                    "Amplitude",
                    &mut obj.behavior_amplitude,
                    0.03,
                    0.1,
                    8.0,
                    2,
                    "m",
                    1.2,
                );
                any_changed |= rs.changed || ra.changed;
                drag_started |= rs.drag_started || ra.drag_started;
                drag_released |= rs.drag_released || ra.drag_released;
            }
        }

        if self.ui.collapsing_header("Material & PBR Surface", true) {
            let mut preset_pick = usize::MAX;
            let row1 = ["Wet Slate", "Gold", "Ember"];
            let row2 = ["Steel", "Timber", "Neon Jade"];
            let mut p1 = usize::MAX;
            let mut p2 = usize::MAX;
            if self.ui.segmented_pills("##mat_p1", &row1, &mut p1) {
                preset_pick = p1;
            }
            if self.ui.segmented_pills("##mat_p2", &row2, &mut p2) {
                preset_pick = p2 + 3;
            }
            if let Some(pr) = MATERIAL_PRESETS.get(preset_pick) {
                obj.base_rgb = pr.rgb;
                obj.metallic = pr.metallic;
                obj.roughness = pr.roughness;
                obj.clearcoat = pr.clearcoat;
                obj.emissive_strength = pr.emissive;
                any_changed = true;
                drag_started = true;
                drag_released = true;
            }

            let rc = self.ui.color_picker_rgb("Albedo RGB", &mut obj.base_rgb);
            let r_met =
                self.ui
                    .drag_f32("Metallic", &mut obj.metallic, 0.008, 0.0, 1.0, 2, "", 0.1);
            let r_rgh = self.ui.drag_f32(
                "Roughness",
                &mut obj.roughness,
                0.008,
                0.04,
                1.0,
                2,
                "",
                0.4,
            );
            let r_cc =
                self.ui
                    .drag_f32("Clearcoat", &mut obj.clearcoat, 0.008, 0.0, 1.0, 2, "", 0.0);
            let r_em = self.ui.drag_f32(
                "Emissive",
                &mut obj.emissive_strength,
                0.04,
                0.0,
                12.0,
                2,
                "",
                0.0,
            );
            for r in [rc, r_met, r_rgh, r_cc, r_em] {
                any_changed |= r.changed;
                drag_started |= r.drag_started;
                drag_released |= r.drag_released;
            }
        }

        if (obj.role == GameplayRole::PointLightNode || obj.light_lumens > 1.0)
            && self.ui.collapsing_header("Point Light", true)
        {
            let rl = self.ui.drag_f32(
                "Intensity",
                &mut obj.light_lumens,
                15.0,
                0.0,
                15_000.0,
                0,
                "lm",
                1_600.0,
            );
            let rr = self.ui.drag_f32(
                "Range",
                &mut obj.light_range_m,
                0.1,
                1.0,
                60.0,
                1,
                "m",
                14.0,
            );
            any_changed |= rl.changed || rr.changed;
            drag_started |= rl.drag_started || rr.drag_started;
            drag_released |= rl.drag_released || rr.drag_released;
        }

        if drag_started {
            self.undo
                .begin_coalesced_drag("Edit Property", &snapshot_before, Some(sel_uid));
        }
        if any_changed {
            // Propagate position delta to direct/transitive children when scrubbing parent Position!
            let pos_delta = obj.position - snapshot_before[idx].position;
            obj.sync_to_engine(ctx);
            self.objects[idx] = obj;
            if pos_delta.length_sq() > 1e-8 {
                let kids = expand_with_descendants(&self.objects, &[sel_uid]);
                for &kid_id in &kids {
                    if kid_id != sel_uid {
                        if let Some(ch) = self.objects.iter_mut().find(|o| o.uid == kid_id) {
                            ch.position += pos_delta;
                            ch.sync_to_engine(ctx);
                        }
                    }
                }
            }
        }
        if drag_released {
            self.undo.commit_coalesced_drag(&self.objects);
        }

        self.ui.end_panel();
    }

    #[allow(clippy::too_many_lines)]
    pub(super) fn draw_bottom_shelf(
        &mut self,
        ctx: &mut EngineContext,
        rect: Rect,
        drop_pos: Vec3,
    ) {
        self.ui
            .begin_panel(rect, "Studio Workspace Dock", self.ui.theme.accent_teal);

        // Header Tab Strip (`+ Prefabs | Node Graph | Luau & Path | Scenes & Assets`):
        let tab_rect = Rect::new(
            (rect.x + 178.0).min(rect.x + rect.width - 120.0),
            rect.y + 3.0,
            (rect.width - 188.0).clamp(160.0, 440.0),
            22.0,
        );
        self.ui.pop_clip();
        let _ = self.ui.segmented_pills_in_rect(
            tab_rect,
            "##dock_tabs",
            &["+ Prefabs", "Node Graph", "Luau & Path", "Scenes & Assets"],
            &mut self.bottom_dock_tab,
        );
        self.ui.push_clip(Rect::new(
            rect.x + 2.0,
            rect.y + 29.0,
            (rect.width - 4.0).max(8.0),
            (rect.height - 30.0).max(8.0),
        ));

        match self.bottom_dock_tab {
            0 => {
                let items: [(usize, &str, Color); 8] = [
                    (
                        CMD_ADD_PLATFORM,
                        "+ Platform",
                        Color::rgba8(92, 104, 128, 255),
                    ),
                    (CMD_ADD_CRATE, "+ Physics Crate", self.ui.theme.accent_ember),
                    (
                        CMD_ADD_SPHERE,
                        "+ Physics Sphere",
                        Color::rgba8(66, 138, 235, 255),
                    ),
                    (
                        CMD_ADD_PILLAR,
                        "+ Stone Column",
                        Color::rgba8(136, 142, 154, 255),
                    ),
                    (
                        CMD_ADD_BOUNCER,
                        "+ Bouncy Pad",
                        Color::rgba8(168, 88, 238, 255),
                    ),
                    (CMD_ADD_GOAL_ORB, "+ Goal Orb", self.ui.theme.accent_gold),
                    (
                        CMD_ADD_POINT_LIGHT,
                        "+ Point Light",
                        Color::rgba8(232, 184, 72, 255),
                    ),
                    (CMD_ADD_SPAWN, "+ Player Spawn", self.ui.theme.accent_teal),
                ];
                let pad = 10.0_f32;
                let gap = 7.0_f32;
                let avail_w = (rect.width - pad * 2.0).max(120.0);
                let cols = 4usize;
                let btn_w = ((avail_w - gap * (cols as f32 - 1.0)) / (cols as f32)).max(48.0);
                let btn_h = 31.0_f32;
                let base_y = rect.y + 36.0;

                for (i, &(cmd, label, col)) in items.iter().enumerate() {
                    let r_idx = i / cols;
                    let c_idx = i % cols;
                    let br = Rect::new(
                        rect.x + pad + (c_idx as f32) * (btn_w + gap),
                        base_y + (r_idx as f32) * (btn_h + 6.0),
                        btn_w,
                        btn_h,
                    );
                    if self.ui.button_in_rect(br, label, Some(col), false) {
                        self.execute_command(ctx, cmd, drop_pos);
                    }
                }
            }
            1 => {
                // Visual Bezier Node Graph (`ImmediateUi::node_canvas`):
                let ctrl_w = 168.0_f32;
                let graph_rect = Rect::new(
                    rect.x + 8.0,
                    rect.y + 33.0,
                    (rect.width - ctrl_w - 20.0).max(120.0),
                    (rect.height - 40.0).max(64.0),
                );
                let wet = if self.weather_idx >= 2 { 1.0 } else { 0.15 };
                let (cc_eval, em_eval) =
                    self.node_graph.evaluate_outputs(wet, self.editor_clock_sec);
                let _ = self.ui.node_canvas(
                    graph_rect,
                    "##studio_node_graph",
                    &mut self.node_graph.nodes,
                    &mut self.node_graph.links,
                    &mut self.node_graph.canvas_state,
                );
                let side_x = graph_rect.x + graph_rect.width + 8.0;
                let live_btn = Rect::new(side_x, graph_rect.y + 2.0, ctrl_w - 4.0, 26.0);
                if self.ui.button_in_rect(
                    live_btn,
                    if self.node_graph.apply_live_to_selected {
                        "Live Drive: ON"
                    } else {
                        "Drive Selected"
                    },
                    Some(self.ui.theme.accent_ember),
                    self.node_graph.apply_live_to_selected,
                ) {
                    self.node_graph.apply_live_to_selected =
                        !self.node_graph.apply_live_to_selected;
                }
                self.ui.draw_text_clipped(
                    UiLayer::Panel,
                    "Drag Out->In pins!",
                    Vec2::new(side_x, graph_rect.y + 34.0),
                    11.0,
                    self.ui.theme.text_muted,
                    ctrl_w,
                );
                self.ui.draw_text_clipped(
                    UiLayer::Panel,
                    "RMB pin unlinks.",
                    Vec2::new(side_x, graph_rect.y + 50.0),
                    11.0,
                    self.ui.theme.text_muted,
                    ctrl_w,
                );
                if self.node_graph.apply_live_to_selected {
                    if let Some(sel) = self.selected_uid {
                        if let Some(obj) = self.objects.iter_mut().find(|o| o.uid == sel) {
                            if let Some(cc) = cc_eval {
                                obj.clearcoat = cc;
                            }
                            if let Some(em) = em_eval {
                                obj.emissive_strength = em;
                            }
                            obj.sync_to_engine(ctx);
                        }
                    }
                }
            }
            2 => {
                // Live Luau Behavior & 3D Trajectory Preview Dock:
                if let Some(sel) = self.selected_uid {
                    if let Some(idx) = self.objects.iter().position(|o| o.uid == sel) {
                        let mut b_idx = self.objects[idx].behavior as usize;
                        if self.ui.segmented_pills(
                            "##dock_luau_beh",
                            &["None", "Hover Sine", "Patrol X", "Orbit Circle", "Spin Y"],
                            &mut b_idx,
                        ) {
                            self.objects[idx].behavior = LuauBehaviorKind::ALL[b_idx.min(4)];
                        }
                        let snippet = self.objects[idx].behavior.luau_snippet(
                            self.objects[idx].behavior_speed,
                            self.objects[idx].behavior_amplitude,
                        );
                        for line in snippet.lines() {
                            self.ui.muted_label(line);
                        }
                    }
                } else {
                    self.ui
                        .muted_label("Select an object to attach a live Luau script & 3D path!");
                }
            }
            _ => {
                // `.mrks` Scene Browser & Procedural PBR Texture / Asset Importer:
                let _ = self.ui.text_input(
                    "##scene_path_in",
                    "scenes/creator_playground.mrks",
                    &mut self.asset_shelf.custom_asset_path,
                );
                let row = Rect::new(rect.x + 10.0, rect.y + 64.0, rect.width - 20.0, 26.0);
                let bw = ((row.width - 18.0) / 4.0).max(60.0);
                if self.ui.button_in_rect(
                    Rect::new(row.x, row.y, bw, 26.0),
                    "Load .mrks",
                    Some(self.ui.theme.accent_teal),
                    false,
                ) {
                    self.execute_command(ctx, CMD_LOAD_SCENE, drop_pos);
                }
                if self.ui.button_in_rect(
                    Rect::new(row.x + bw + 6.0, row.y, bw, 26.0),
                    "Tex: Slate",
                    None,
                    false,
                ) {
                    if let Some(obj) = self
                        .selected_uid
                        .and_then(|id| self.objects.iter().find(|o| o.uid == id))
                    {
                        StudioAssetShelf::apply_procedural_texture(ctx, obj, 0);
                        self.ui
                            .push_toast("Applied Checker Slate Texture", self.ui.theme.accent_teal);
                    }
                }
                if self.ui.button_in_rect(
                    Rect::new(row.x + (bw + 6.0) * 2.0, row.y, bw, 26.0),
                    "Tex: Brick",
                    None,
                    false,
                ) {
                    if let Some(obj) = self
                        .selected_uid
                        .and_then(|id| self.objects.iter().find(|o| o.uid == id))
                    {
                        StudioAssetShelf::apply_procedural_texture(ctx, obj, 1);
                        self.ui.push_toast(
                            "Applied Coursework Brick Texture",
                            self.ui.theme.accent_ember,
                        );
                    }
                }
                if self.ui.button_in_rect(
                    Rect::new(row.x + (bw + 6.0) * 3.0, row.y, bw, 26.0),
                    "Tex: Turing #51",
                    Some(self.ui.theme.accent_gold),
                    false,
                ) {
                    if let Some(obj) = self
                        .selected_uid
                        .and_then(|id| self.objects.iter().find(|o| o.uid == id))
                    {
                        StudioAssetShelf::apply_procedural_texture(ctx, obj, 2);
                        self.ui.push_toast(
                            "Synthesized Gray-Scott Turing Frost Texture!",
                            self.ui.theme.accent_gold,
                        );
                    }
                }
            }
        }
        self.ui.end_panel();
    }

    #[allow(clippy::too_many_lines)]
    pub(super) fn draw_overlays_and_status(
        &mut self,
        ctx: &mut EngineContext,
        rects: WorkspaceRects,
        drop_pos: Vec3,
    ) {
        if let Some(center) = self.pie_menu_center {
            let slices = [
                PieSlice {
                    label: "Physics Crate",
                    shortcut: "Dyn",
                    accent: self.ui.theme.accent_ember,
                },
                PieSlice {
                    label: "Goal Orb",
                    shortcut: "Orb",
                    accent: self.ui.theme.accent_gold,
                },
                PieSlice {
                    label: "Platform",
                    shortcut: "Box",
                    accent: Color::LIGHTGRAY,
                },
                PieSlice {
                    label: "Bouncy Pad",
                    shortcut: "Jump",
                    accent: Color::PURPLE,
                },
                PieSlice {
                    label: "Physics Sphere",
                    shortcut: "Ball",
                    accent: Color::SKYBLUE,
                },
                PieSlice {
                    label: "Stone Column",
                    shortcut: "Cyl",
                    accent: Color::GRAY,
                },
                PieSlice {
                    label: "Point Light",
                    shortcut: "Lamp",
                    accent: Color::GOLD,
                },
                PieSlice {
                    label: "Player Spawn",
                    shortcut: "Start",
                    accent: self.ui.theme.accent_teal,
                },
            ];
            let cmds = [
                CMD_ADD_CRATE,
                CMD_ADD_GOAL_ORB,
                CMD_ADD_PLATFORM,
                CMD_ADD_BOUNCER,
                CMD_ADD_SPHERE,
                CMD_ADD_PILLAR,
                CMD_ADD_POINT_LIGHT,
                CMD_ADD_SPAWN,
            ];
            if let Some(pick) = self.ui.pie_menu(center, "Add", &slices) {
                self.pie_menu_center = None;
                if let Some(&cmd) = cmds.get(pick) {
                    let world_drop =
                        gizmo_modal::intersect_ground_plane(ctx, center, self.camera.focus);
                    self.execute_command(ctx, cmd, world_drop);
                }
            }
        }

        let entries = [
            CommandPaletteEntry {
                id: CMD_TOGGLE_PIE,
                category: "Play",
                title: "Toggle Play-In-Editor (Hero + Ballistics + Blast)",
                shortcut: "F5",
            },
            CommandPaletteEntry {
                id: CMD_TOGGLE_SCULPT,
                category: "Mode",
                title: "Toggle 3D Terrain Sculpting Mode",
                shortcut: "Tab",
            },
            CommandPaletteEntry {
                id: CMD_PARENT_SELECTION,
                category: "Hierarchy",
                title: "Parent Multi-Selected Objects to Active",
                shortcut: "Ctrl+P",
            },
            CommandPaletteEntry {
                id: CMD_CLEAR_PARENT,
                category: "Hierarchy",
                title: "Clear Parent on Selected Objects",
                shortcut: "Alt+P",
            },
            CommandPaletteEntry {
                id: CMD_ADD_CRATE,
                category: "Add",
                title: "Spawn Grounded Dynamic Physics Crate",
                shortcut: "Shift+A",
            },
            CommandPaletteEntry {
                id: CMD_ADD_BOUNCER,
                category: "Add",
                title: "Spawn High-Impulse Bouncy Jump Pad",
                shortcut: "Shift+A",
            },
            CommandPaletteEntry {
                id: CMD_ADD_GOAL_ORB,
                category: "Add",
                title: "Spawn Collectible Spinning Goal Orb",
                shortcut: "Shift+A",
            },
            CommandPaletteEntry {
                id: CMD_DUPLICATE,
                category: "Edit",
                title: "Duplicate Selected & Grab",
                shortcut: "Shift+D",
            },
            CommandPaletteEntry {
                id: CMD_DELETE,
                category: "Edit",
                title: "Delete Selected Object(s)",
                shortcut: "X / Del",
            },
            CommandPaletteEntry {
                id: CMD_FRAME_SELECTED,
                category: "View",
                title: "Frame Camera on Selected Object",
                shortcut: "F",
            },
            CommandPaletteEntry {
                id: CMD_MAXIMIZE_VIEWPORT,
                category: "View",
                title: "Toggle Maximize 3D Viewport",
                shortcut: "Ctrl+Space",
            },
            CommandPaletteEntry {
                id: CMD_SAVE_SCENE,
                category: "Scene",
                title: "Save Scene to .mrks File",
                shortcut: "Ctrl+S",
            },
            CommandPaletteEntry {
                id: CMD_LOAD_SCENE,
                category: "Scene",
                title: "Load Scene from .mrks Path",
                shortcut: "Dock",
            },
            CommandPaletteEntry {
                id: CMD_NEW_EMPTY_SCENE,
                category: "Scene",
                title: "New Clean Starter Scene",
                shortcut: "Ctrl+N",
            },
        ];
        if let Some(cmd) = self.ui.command_palette(
            &mut self.palette_open,
            &mut self.palette_query,
            &mut self.palette_sel,
            &entries,
        ) {
            self.execute_command(ctx, cmd, drop_pos);
        }

        // Contextual Status Bar:
        let (u_cnt, r_cnt) = self.undo.counts();
        let telem = if let Some(ref p) = self.pie_session {
            format!(
                "{:.0} FPS  |  {}",
                self.fps_smooth, p.last_ballistic_telemetry
            )
        } else {
            format!(
                "{:.0} FPS  |  {} Objects ({} sel)  |  Undo {} / Redo {}",
                self.fps_smooth,
                self.objects.len(),
                self.multi_selected.len(),
                u_cnt,
                r_cnt
            )
        };

        if self.pie_session.is_some() {
            self.ui.status_bar(
                rects.status_bar,
                &[
                    StatusHint {
                        key: "WASD+Space",
                        action: "Move & Jump",
                    },
                    StatusHint {
                        key: "LMB",
                        action: "Fire 7.62mm (#66)",
                    },
                    StatusHint {
                        key: "G",
                        action: "Friedlander Blast (#69)",
                    },
                    StatusHint {
                        key: "RMB",
                        action: "Aim/Orbit",
                    },
                    StatusHint {
                        key: "Esc / F5",
                        action: "Stop & Restore",
                    },
                ],
                &telem,
            );
        } else if let Some(ref m) = self.modal_op {
            self.ui.status_bar(
                rects.status_bar,
                &[
                    StatusHint {
                        key: "Mouse",
                        action: m.axis.label(),
                    },
                    StatusHint {
                        key: "X / Y / Z",
                        action: "Lock Axis",
                    },
                    StatusHint {
                        key: "Shift / Ctrl",
                        action: "Fine / Snap",
                    },
                    StatusHint {
                        key: "LMB",
                        action: "Confirm",
                    },
                    StatusHint {
                        key: "RMB / Esc",
                        action: "Cancel",
                    },
                ],
                &telem,
            );
        } else if self.sculpt.enabled {
            self.ui.status_bar(
                rects.status_bar,
                &[
                    StatusHint {
                        key: "LMB Drag",
                        action: "Sculpt Terrain",
                    },
                    StatusHint {
                        key: "Shift+LMB",
                        action: "Invert Carve",
                    },
                    StatusHint {
                        key: "RMB",
                        action: "Orbit (+WASD)",
                    },
                    StatusHint {
                        key: "Tab",
                        action: "Object Mode",
                    },
                    StatusHint {
                        key: "F5",
                        action: "Play on Terrain",
                    },
                ],
                &telem,
            );
        } else {
            self.ui.status_bar(
                rects.status_bar,
                &[
                    StatusHint {
                        key: "LMB / Drag",
                        action: "Select / Box Marquee",
                    },
                    StatusHint {
                        key: "Ctrl+P",
                        action: "Parent",
                    },
                    StatusHint {
                        key: "G / R / S",
                        action: "Transform",
                    },
                    StatusHint {
                        key: "Tab",
                        action: "Sculpt",
                    },
                    StatusHint {
                        key: "Shift+A",
                        action: "Add Pie",
                    },
                    StatusHint {
                        key: "F5",
                        action: "Play Game",
                    },
                ],
                &telem,
            );
        }
    }
}
