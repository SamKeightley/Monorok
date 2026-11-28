//! Live In-Window `F12` Studio Inspector, 3D `W`/`E`/`R` Gizmo Ray-Dragger, `F11`/`F9` `PIE`
//! `WorldSnapshot` Pause/Restore, and CPU Frame-Time Flamebar HUD (`TOOL-003`..`TOOL-005`).

use monorok_core::{world_to_screen_px, GpuFrameTimings, Quat, Vec2, Vec3, ViewportRay};
#[cfg(feature = "ui")]
use monorok_core::{Color, Rect};
use monorok_ecs::{Entity, World, WorldSnapshot};
use monorok_input::{KeyCode, MouseButton, RawInputState};
use monorok_scene::SceneEnvironment;

/// Active 3D gizmo manipulation mode inside [`LiveInspectorOverlay`] (`W` / `E` / `R`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LiveGizmoMode {
    #[default]
    Translate,
    Rotate,
    Scale,
}

impl LiveGizmoMode {
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Translate => "TRANSLATE (W)",
            Self::Rotate => "ROTATE (E)",
            Self::Scale => "SCALE (R)",
        }
    }
}

/// Selected 3D world gizmo axis during mouse ray-dragging.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LiveGizmoAxis {
    #[default]
    None,
    X,
    Y,
    Z,
}

impl LiveGizmoAxis {
    #[must_use]
    pub const fn unit_vec(self) -> Vec3 {
        match self {
            Self::None => Vec3::ZERO,
            Self::X => Vec3::X,
            Self::Y => Vec3::Y,
            Self::Z => Vec3::Z,
        }
    }
}

fn distance_point_to_segment_2d(p: Vec2, a: Vec2, b: Vec2) -> f32 {
    let ab = b - a;
    let denom = ab.length_sq();
    if denom <= 1e-5 {
        return (p - a).length();
    }
    let t = ((p - a).dot(ab) / denom).clamp(0.0, 1.0);
    (p - (a + ab * t)).length()
}

/// Live `F12`-toggleable in-game Studio overlay providing click-to-pick entity inspection,
/// interactive 3D `Translate`/`Rotate`/`Scale` gizmo dragging, `F11` `PIE` pause + `F9`
/// [`WorldSnapshot`] rollback, and a real-time 60-sample CPU frame-time flamebar HUD.
#[derive(Clone, Debug)]
pub struct LiveInspectorOverlay {
    pub visible: bool,
    pub pie_paused: bool,
    pub gizmo_mode: LiveGizmoMode,
    pub active_axis: LiveGizmoAxis,
    pub selected_entity: Option<Entity>,
    pub hot_reloads_applied: u64,
    pub gpu_timings: GpuFrameTimings,
    pie_checkpoint: Option<WorldSnapshot>,
    frame_times_ms: [f32; 60],
    frame_cursor: usize,
    prev_cursor_px: Vec2,
}

impl Default for LiveInspectorOverlay {
    fn default() -> Self {
        Self {
            visible: false,
            pie_paused: false,
            gizmo_mode: LiveGizmoMode::Translate,
            active_axis: LiveGizmoAxis::None,
            selected_entity: None,
            hot_reloads_applied: 0,
            gpu_timings: GpuFrameTimings::default(),
            pie_checkpoint: None,
            frame_times_ms: [0.0; 60],
            frame_cursor: 0,
            prev_cursor_px: Vec2::ZERO,
        }
    }
}

impl LiveInspectorOverlay {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub const fn has_pie_checkpoint(&self) -> bool {
        self.pie_checkpoint.is_some()
    }

    /// Updates the live GPU pass timestamp & culling telemetry displayed by [`Self::draw_hud_and_gizmos`].
    pub const fn set_gpu_timings(&mut self, timings: GpuFrameTimings) {
        self.gpu_timings = timings;
    }

    /// Captures an in-memory [`WorldSnapshot`] for instant `PIE` rollback (`F9`).
    pub fn capture_pie_checkpoint(&mut self, world: &World) {
        self.pie_checkpoint = Some(world.capture_snapshot());
    }

    /// Restores the most recently captured [`WorldSnapshot`], if any.
    pub fn restore_pie_checkpoint(&self, world: &mut World) -> bool {
        if let Some(ref snap) = self.pie_checkpoint {
            world.restore_snapshot(snap.clone());
            true
        } else {
            false
        }
    }

    /// Processes `F12` overlay toggle, `F11` `PIE` pause, `F9` snapshot rollback, `W`/`E`/`R`
    /// gizmo mode hotkeys, 3D `ViewportRay` entity picking, and 3D axis ray-dragging.
    ///
    /// Returns `true` when `pie_paused` is active (so the host loop skips simulation stepping).
    #[allow(clippy::too_many_lines)]
    pub fn step_input_and_gizmos(
        &mut self,
        raw_input: &RawInputState,
        world: &mut World,
        env: &SceneEnvironment,
        viewport_extent: (u32, u32),
        frame_dt_sec: f32,
    ) -> bool {
        self.frame_times_ms[self.frame_cursor] = (frame_dt_sec * 1_000.0).clamp(0.05, 100.0);
        self.frame_cursor = (self.frame_cursor + 1) % self.frame_times_ms.len();

        if raw_input.key_just_pressed(KeyCode::F12) {
            self.visible = !self.visible;
            if !self.visible {
                self.active_axis = LiveGizmoAxis::None;
            }
        }

        if !self.visible {
            self.prev_cursor_px =
                Vec2::new(raw_input.cursor_position.0, raw_input.cursor_position.1);
            return false;
        }

        if raw_input.key_just_pressed(KeyCode::F11) {
            if !self.pie_paused && self.pie_checkpoint.is_none() {
                self.pie_checkpoint = Some(world.capture_snapshot());
            }
            self.pie_paused = !self.pie_paused;
        }
        if raw_input.key_just_pressed(KeyCode::F9) {
            let _ = self.restore_pie_checkpoint(world);
        }
        if raw_input.key_just_pressed(KeyCode::KeyW) {
            self.gizmo_mode = LiveGizmoMode::Translate;
        } else if raw_input.key_just_pressed(KeyCode::KeyE) {
            self.gizmo_mode = LiveGizmoMode::Rotate;
        } else if raw_input.key_just_pressed(KeyCode::KeyR) {
            self.gizmo_mode = LiveGizmoMode::Scale;
        }

        if let Some(sel) = self.selected_entity {
            if !world.is_alive(sel) {
                self.selected_entity = None;
                self.active_axis = LiveGizmoAxis::None;
            }
        }

        let vp = Vec2::new(
            viewport_extent.0.max(1) as f32,
            viewport_extent.1.max(1) as f32,
        );
        let cursor = Vec2::new(raw_input.cursor_position.0, raw_input.cursor_position.1);
        let cursor_delta = cursor - self.prev_cursor_px;
        self.prev_cursor_px = cursor;

        if raw_input.mouse_just_pressed(MouseButton::Left) {
            let mut hit_axis = LiveGizmoAxis::None;
            if let Some(sel) = self.selected_entity {
                if let Some(tr) = world.transforms.get(sel) {
                    let cam_dist = (tr.position - env.camera_eye).length().max(1.0);
                    let axis_len = (cam_dist * 0.18).clamp(0.6, 8.0);
                    if let Some(orig_px) = world_to_screen_px(
                        tr.position,
                        vp,
                        env.camera_eye,
                        env.camera_target,
                        env.fov_y_degrees,
                    ) {
                        let mut best_d = 18.0_f32;
                        for (ax, dir) in [
                            (LiveGizmoAxis::X, Vec3::X),
                            (LiveGizmoAxis::Y, Vec3::Y),
                            (LiveGizmoAxis::Z, Vec3::Z),
                        ] {
                            if let Some(tip_px) = world_to_screen_px(
                                tr.position + dir * axis_len,
                                vp,
                                env.camera_eye,
                                env.camera_target,
                                env.fov_y_degrees,
                            ) {
                                let d = distance_point_to_segment_2d(cursor, orig_px, tip_px);
                                if d < best_d {
                                    best_d = d;
                                    hit_axis = ax;
                                }
                            }
                        }
                    }
                }
            }

            if hit_axis == LiveGizmoAxis::None {
                self.active_axis = LiveGizmoAxis::None;
                let ray = ViewportRay::from_screen_px(
                    cursor,
                    vp,
                    env.camera_eye,
                    env.camera_target,
                    env.fov_y_degrees,
                );
                let mut best_t = f32::INFINITY;
                let mut picked = None;
                for (ent, rend) in world.renderables.iter() {
                    if !rend.visible {
                        continue;
                    }
                    if let Some(tr) = world.transforms.get(ent) {
                        let half = Vec3::new(
                            tr.scale.x.abs().max(0.35) * 0.65,
                            tr.scale.y.abs().max(0.35) * 0.65,
                            tr.scale.z.abs().max(0.35) * 0.65,
                        );
                        if let Some(t) = ray.intersect_aabb(tr.position - half, tr.position + half)
                        {
                            if t < best_t {
                                best_t = t;
                                picked = Some(ent);
                            }
                        }
                    }
                }
                self.selected_entity = picked;
            } else {
                self.active_axis = hit_axis;
            }
        } else if !raw_input.is_mouse_down(MouseButton::Left) {
            self.active_axis = LiveGizmoAxis::None;
        } else if self.active_axis != LiveGizmoAxis::None && cursor_delta.length_sq() > 1e-4 {
            if let Some(sel) = self.selected_entity {
                if let Some(&curr_tr) = world.transforms.get(sel) {
                    let axis_vec = self.active_axis.unit_vec();
                    let cam_dist = (curr_tr.position - env.camera_eye).length().max(1.0);
                    let axis_len = (cam_dist * 0.18).clamp(0.6, 8.0);
                    let screen_dir = if let (Some(o_px), Some(t_px)) = (
                        world_to_screen_px(
                            curr_tr.position,
                            vp,
                            env.camera_eye,
                            env.camera_target,
                            env.fov_y_degrees,
                        ),
                        world_to_screen_px(
                            curr_tr.position + axis_vec * axis_len,
                            vp,
                            env.camera_eye,
                            env.camera_target,
                            env.fov_y_degrees,
                        ),
                    ) {
                        let d = t_px - o_px;
                        if d.length_sq() > 1.0 {
                            d.normalize_or_zero()
                        } else {
                            Vec2::new(1.0, 0.0)
                        }
                    } else {
                        Vec2::new(1.0, 0.0)
                    };

                    let signed_px = cursor_delta.dot(screen_dir);
                    let world_per_px = (cam_dist * 0.0022).clamp(0.001, 0.25);
                    let mut next_tr = curr_tr;
                    match self.gizmo_mode {
                        LiveGizmoMode::Translate => {
                            next_tr.position += axis_vec * (signed_px * world_per_px);
                        }
                        LiveGizmoMode::Rotate => {
                            let dq = Quat::from_axis_angle(axis_vec, signed_px * 0.015);
                            next_tr.rotation = (dq * next_tr.rotation).normalize();
                        }
                        LiveGizmoMode::Scale => {
                            let ds = signed_px * 0.01;
                            next_tr.scale = Vec3::new(
                                (next_tr.scale.x + axis_vec.x * ds).max(0.05),
                                (next_tr.scale.y + axis_vec.y * ds).max(0.05),
                                (next_tr.scale.z + axis_vec.z * ds).max(0.05),
                            );
                        }
                    }
                    let tick = world.tick;
                    world.transforms.insert_tracked(sel, next_tr, tick);
                    world
                        .previous_transforms
                        .insert(sel, monorok_ecs::PreviousTransform(next_tr));
                }
            }
        }

        self.pie_paused
    }

    /// Emits 3D RGB `X`/`Y`/`Z` viewport gizmo handles, entity selection ring, and the Studio
    /// Inspector + 60-frame CPU Flamebar HUD directly onto `canvas_2d`.
    #[cfg(feature = "ui")]
    #[allow(clippy::too_many_lines)]
    pub fn draw_hud_and_gizmos(
        &self,
        canvas: &mut monorok_2d::Canvas2D,
        world: &World,
        env: &SceneEnvironment,
        viewport_extent: (u32, u32),
    ) {
        if !self.visible {
            return;
        }
        let vp = Vec2::new(
            viewport_extent.0.max(1) as f32,
            viewport_extent.1.max(1) as f32,
        );

        if let Some(sel) = self.selected_entity {
            if let Some(tr) = world.transforms.get(sel) {
                let cam_dist = (tr.position - env.camera_eye).length().max(1.0);
                let axis_len = (cam_dist * 0.18).clamp(0.6, 8.0);
                if let Some(orig_px) = world_to_screen_px(
                    tr.position,
                    vp,
                    env.camera_eye,
                    env.camera_target,
                    env.fov_y_degrees,
                ) {
                    canvas.circle_stroke(orig_px, 14.0, 2.0, Color::new(1.0, 0.84, 0.22, 0.92));
                    for (ax, dir, base_col) in [
                        (
                            LiveGizmoAxis::X,
                            Vec3::X,
                            Color::new(0.96, 0.26, 0.24, 0.95),
                        ),
                        (
                            LiveGizmoAxis::Y,
                            Vec3::Y,
                            Color::new(0.24, 0.90, 0.38, 0.95),
                        ),
                        (
                            LiveGizmoAxis::Z,
                            Vec3::Z,
                            Color::new(0.28, 0.56, 0.98, 0.95),
                        ),
                    ] {
                        if let Some(tip_px) = world_to_screen_px(
                            tr.position + dir * axis_len,
                            vp,
                            env.camera_eye,
                            env.camera_target,
                            env.fov_y_degrees,
                        ) {
                            let col = if self.active_axis == ax {
                                Color::new(1.0, 0.95, 0.25, 1.0)
                            } else {
                                base_col
                            };
                            canvas.line(orig_px, tip_px, 3.5, col);
                            canvas.circle(tip_px, 5.0, col);
                        }
                    }
                }
            }
        }

        let panel_w = 340.0_f32.min((vp.x - 24.0).max(160.0));
        let panel_x = (vp.x - panel_w - 12.0).max(8.0);
        let panel = Rect::new(panel_x, 12.0, panel_w, 214.0);
        canvas.rounded_rect(panel, 8.0, Color::new(0.06, 0.08, 0.12, 0.88));
        canvas.rounded_rect_stroke(panel, 8.0, 1.5, Color::new(0.28, 0.62, 0.95, 0.85));

        let status = if self.pie_paused {
            "MONOROK STUDIO [F12] - PIE PAUSED (F11/F9)"
        } else {
            "MONOROK STUDIO [F12] - LIVE PIE (F11 PAUSE)"
        };
        canvas.text(
            status,
            Vec2::new(panel_x + 10.0, 20.0),
            13.0,
            Color::new(0.92, 0.96, 1.0, 0.98),
        );
        canvas.text(
            format!(
                "GIZMO: {} | ENTS: {} | RELOADS: {}",
                self.gizmo_mode.label(),
                world.entity_count(),
                self.hot_reloads_applied
            ),
            Vec2::new(panel_x + 10.0, 39.0),
            12.0,
            Color::new(0.70, 0.84, 0.98, 0.95),
        );

        if let Some(sel) = self.selected_entity {
            if let Some(tr) = world.transforms.get(sel) {
                canvas.text(
                    format!(
                        "SEL #{}: ({:.2}, {:.2}, {:.2})",
                        sel.index, tr.position.x, tr.position.y, tr.position.z
                    ),
                    Vec2::new(panel_x + 10.0, 58.0),
                    12.0,
                    Color::new(1.0, 0.86, 0.36, 0.98),
                );
            }
        } else {
            canvas.text(
                "LMB: Pick Entity | W/E/R: Gizmo Mode",
                Vec2::new(panel_x + 10.0, 58.0),
                12.0,
                Color::new(0.62, 0.68, 0.76, 0.92),
            );
        }

        // Hardware GPU pass timestamp breakdown + stacked pass flamebar (`PROF-002`, `TOOL-005`)
        let gt = self.gpu_timings;
        let (p0_lbl, p1_lbl) = if gt.modern_tier_active {
            ("VIS", "HIZ")
        } else {
            ("RT", "SVGF")
        };
        canvas.text(
            format!(
                "GPU {:.2}ms | {p0_lbl} {:.2} | {p1_lbl} {:.2} | POST {:.2} | UI {:.2}",
                gt.total_gpu_ms,
                gt.primary_or_vis_ms,
                gt.denoise_or_hiz_ms,
                gt.post_or_shade_ms,
                gt.ui_composite_ms
            ),
            Vec2::new(panel_x + 10.0, 77.0),
            11.0,
            Color::new(0.48, 0.94, 0.76, 0.96),
        );
        canvas.text(
            format!(
                "TIER: {} | CULLED: {} | LOD SW: {}",
                if gt.modern_tier_active {
                    "MODERN VIS64"
                } else {
                    "HIGH-END RT"
                },
                gt.culled_primitives,
                gt.lod_switches
            ),
            Vec2::new(panel_x + 10.0, 94.0),
            11.0,
            Color::new(0.76, 0.82, 0.94, 0.94),
        );

        let graph_x = panel_x + 10.0;
        let graph_w = panel_w - 20.0;
        let gpu_bar_y = 112.0;
        let gpu_bar_h = 8.0;
        canvas.rect(
            Rect::new(graph_x, gpu_bar_y, graph_w, gpu_bar_h),
            Color::new(0.03, 0.04, 0.07, 0.92),
        );
        let gpu_denom = gt.total_gpu_ms.max(16.67);
        let mut x_cur = graph_x;
        for (ms_part, seg_col) in [
            (gt.primary_or_vis_ms, Color::new(0.24, 0.74, 0.98, 0.95)),
            (gt.denoise_or_hiz_ms, Color::new(0.68, 0.44, 0.98, 0.95)),
            (gt.post_or_shade_ms, Color::new(0.98, 0.68, 0.22, 0.95)),
            (gt.ui_composite_ms, Color::new(0.26, 0.92, 0.56, 0.95)),
        ] {
            let w_px = ((ms_part.max(0.0) / gpu_denom) * graph_w).min(graph_x + graph_w - x_cur);
            if w_px >= 0.5 {
                canvas.rect(Rect::new(x_cur, gpu_bar_y, w_px, gpu_bar_h), seg_col);
                x_cur += w_px;
            }
        }

        // 60-sample rolling CPU frame-time flamebar (`<= 16.6 ms` budget reference line)
        let graph_y = 126.0;
        let graph_h = 68.0;
        canvas.rect(
            Rect::new(graph_x, graph_y, graph_w, graph_h),
            Color::new(0.03, 0.04, 0.07, 0.90),
        );
        let bar_w = (graph_w / 60.0).max(1.5);
        for i in 0..60usize {
            let sample_idx = (self.frame_cursor + i) % 60;
            let ms = self.frame_times_ms[sample_idx];
            let norm = (ms / 33.33).clamp(0.04, 1.0);
            let bh = norm * (graph_h - 4.0);
            let col = if ms <= 8.5 {
                Color::new(0.22, 0.88, 0.48, 0.92)
            } else if ms <= 16.8 {
                Color::new(0.96, 0.76, 0.20, 0.92)
            } else {
                Color::new(0.96, 0.30, 0.28, 0.95)
            };
            canvas.rect(
                Rect::new(
                    graph_x + (i as f32) * bar_w,
                    graph_y + graph_h - bh - 2.0,
                    (bar_w - 1.0).max(1.0),
                    bh,
                ),
                col,
            );
        }
        let line_16ms_y = graph_y + graph_h - 0.5 * (graph_h - 4.0);
        canvas.line(
            Vec2::new(graph_x, line_16ms_y),
            Vec2::new(graph_x + graph_w, line_16ms_y),
            1.0,
            Color::new(1.0, 1.0, 1.0, 0.32),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use monorok_ecs::{Renderable, Transform};

    #[test]
    fn f12_overlay_picks_3d_entity_drags_gizmo_axis_and_restores_pie_snapshot() {
        let mut world = World::new();
        let ent = world.spawn();
        world
            .transforms
            .insert(ent, Transform::from_xyz(0.0, 0.0, -5.0));
        world.renderables.insert(
            ent,
            Renderable {
                meshlet_asset_id: 0,
                material_slot: 0,
                cast_shadows: true,
                visible: true,
                culled: false,
            },
        );
        let env = SceneEnvironment {
            camera_eye: Vec3::new(0.0, 0.0, 0.0),
            camera_target: Vec3::new(0.0, 0.0, -5.0),
            fov_y_degrees: 60.0,
            ..SceneEnvironment::default()
        };

        let mut overlay = LiveInspectorOverlay::new();
        let mut input = RawInputState::new();

        // 1. Toggle F12 open + pause PIE via F11 (auto-captures WorldSnapshot at x = 0.0)
        input.begin_frame();
        input.press_key(KeyCode::F12);
        assert!(!overlay.step_input_and_gizmos(&input, &mut world, &env, (800, 600), 0.016));
        assert!(overlay.visible);

        input.begin_frame();
        input.press_key(KeyCode::F11);
        assert!(overlay.step_input_and_gizmos(&input, &mut world, &env, (800, 600), 0.016));
        assert!(overlay.pie_paused);
        assert!(overlay.has_pie_checkpoint());

        // 2. Click center `(400, 300)` to pick `ent` via 3D `ViewportRay`
        input.begin_frame();
        input.set_cursor_position(400.0, 300.0, 800, 600);
        input.press_mouse_button(MouseButton::Left);
        let _ = overlay.step_input_and_gizmos(&input, &mut world, &env, (800, 600), 0.016);
        assert_eq!(overlay.selected_entity, Some(ent));
        input.release_mouse_button(MouseButton::Left);

        // 3. Click along the projected `+X` gizmo handle (`(430, 300)`) and drag right to `(510, 300)`
        input.begin_frame();
        input.set_cursor_position(430.0, 300.0, 800, 600);
        input.press_mouse_button(MouseButton::Left);
        let _ = overlay.step_input_and_gizmos(&input, &mut world, &env, (800, 600), 0.016);
        assert_eq!(overlay.active_axis, LiveGizmoAxis::X);

        input.begin_frame();
        input.set_cursor_position(510.0, 300.0, 800, 600);
        let _ = overlay.step_input_and_gizmos(&input, &mut world, &env, (800, 600), 0.016);
        let dragged_x = world.transforms.get(ent).unwrap().position.x;
        assert!(dragged_x > 0.25);

        #[cfg(feature = "ui")]
        {
            overlay.set_gpu_timings(GpuFrameTimings {
                total_gpu_ms: 4.20,
                primary_or_vis_ms: 2.10,
                denoise_or_hiz_ms: 0.95,
                post_or_shade_ms: 0.80,
                ui_composite_ms: 0.35,
                culled_primitives: 14,
                lod_switches: 3,
                modern_tier_active: false,
            });
            assert!((overlay.gpu_timings.total_gpu_ms - 4.20).abs() < 1e-4);
            let mut c2d = monorok_2d::Canvas2D::new();
            overlay.draw_hud_and_gizmos(&mut c2d, &world, &env, (800, 600));
            assert!(!c2d.is_empty());
        }

        // 4. Press F9 to roll back `WorldSnapshot` to `x == 0.0`!
        input.begin_frame();
        input.release_mouse_button(MouseButton::Left);
        input.press_key(KeyCode::F9);
        let _ = overlay.step_input_and_gizmos(&input, &mut world, &env, (800, 600), 0.016);
        assert!(world.transforms.get(ent).unwrap().position.x.abs() < 1e-5);
    }
}
