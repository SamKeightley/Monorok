//! Zero-Mode-Switch Turntable Camera, Multi-Selection Box Marquee, 3D Viewport Axis Gizmos (`W/E/R`),
//! Parent-Child Hierarchy Link Lines, and Modal Transform Operators (`G` Grab, `R` Rotate, `S` Scale
//! + `X/Y/Z` Axis Lock) (`TOOL-009`).

use monorok_core::{Color, Quat, Rect, Vec2, Vec3, ViewportRay};
use monorok_input::{KeyCode, MouseButton};
use monorok_ui::{ImmediateUi, UiLayer};

use super::model::{EditorObject, EditorUndoStack};
use crate::EngineContext;

/// Active 3D gizmo tool in the viewport header (`W` / `E` / `R`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ActiveGizmoTool {
    Move = 0,
    Rotate = 1,
    Scale = 2,
}

/// Axis constraint during gizmo drag or modal `G / R / S`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TransformAxisLock {
    FreeViewPlane,
    AxisX,
    AxisY,
    AxisZ,
}

impl TransformAxisLock {
    #[must_use]
    pub const fn unit_vec(self) -> Option<Vec3> {
        match self {
            Self::FreeViewPlane => None,
            Self::AxisX => Some(Vec3::X),
            Self::AxisY => Some(Vec3::Y),
            Self::AxisZ => Some(Vec3::Z),
        }
    }

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::FreeViewPlane => "Free View-Plane",
            Self::AxisX => "Global X Locked",
            Self::AxisY => "Global Y Locked",
            Self::AxisZ => "Global Z Locked",
        }
    }
}

/// Active `G / R / S` modal operator state supporting multi-object + hierarchy child transforms!
#[derive(Clone, Debug)]
pub struct ModalTransformOp {
    pub tool: ActiveGizmoTool,
    pub axis: TransformAxisLock,
    pub start_cursor_px: Vec2,
    pub pivot_uid: u64,
    pub pivot_pos: Vec3,
    pub affected_uids: Vec<u64>,
    pub initial_objects: Vec<EditorObject>,
    pub from_gizmo_handle: bool,
}

/// Smooth turntable & fly camera rig with critically-damped `F` Frame-Selected glide.
#[derive(Clone, Copy, Debug)]
pub struct EditorOrbitCamera {
    pub focus: Vec3,
    pub desired_focus: Vec3,
    pub distance: f32,
    pub desired_distance: f32,
    pub yaw_rad: f32,
    pub pitch_rad: f32,
}

impl Default for EditorOrbitCamera {
    fn default() -> Self {
        Self {
            focus: Vec3::new(0.0, 0.9, 0.0),
            desired_focus: Vec3::new(0.0, 0.9, 0.0),
            distance: 13.5,
            desired_distance: 13.5,
            yaw_rad: 0.58,
            pitch_rad: -0.44,
        }
    }
}

impl EditorOrbitCamera {
    #[must_use]
    pub fn eye(&self) -> Vec3 {
        let cp = self.pitch_rad.cos();
        let sp = self.pitch_rad.sin();
        let sy = self.yaw_rad.sin();
        let cy = self.yaw_rad.cos();
        let offset = Vec3::new(sy * cp, -sp, cy * cp) * self.distance;
        self.focus + offset
    }

    pub fn frame_target(&mut self, pos: Vec3, scale: Vec3) {
        self.desired_focus = pos;
        let radius = scale.length().max(1.2);
        self.desired_distance = (radius * 3.2).clamp(4.0, 45.0);
    }

    pub fn step_and_apply(
        &mut self,
        ctx: &mut EngineContext,
        viewport_rect: Rect,
        ui_blocking: bool,
        modal_active: bool,
        dt: f32,
    ) {
        let cursor = ctx.mouse_pos();
        let in_vp = cursor.x >= viewport_rect.x
            && cursor.x <= viewport_rect.x + viewport_rect.width
            && cursor.y >= viewport_rect.y
            && cursor.y <= viewport_rect.y + viewport_rect.height;

        if in_vp && !ui_blocking && !modal_active {
            let (dx, dy) = ctx.mouse_delta();
            let shift = ctx.is_key_down(KeyCode::ShiftLeft) || ctx.is_key_down(KeyCode::ShiftRight);
            let mmb = ctx.is_mouse_down(MouseButton::Middle);
            let rmb = ctx.is_mouse_down(MouseButton::Right);
            let alt_lmb = ctx.is_key_down(KeyCode::AltLeft) && ctx.is_mouse_down(MouseButton::Left);

            if (mmb && shift) || (rmb && shift && !ctx.is_key_down(KeyCode::KeyW)) {
                let fwd = (self.focus - self.eye()).normalize_or_zero();
                let right = fwd.cross(Vec3::Y).normalize_or_zero();
                let up = right.cross(fwd).normalize_or_zero();
                let pan_speed = self.distance * 0.0016;
                let delta = (-right * dx + up * dy) * pan_speed;
                self.focus += delta;
                self.desired_focus += delta;
            } else if mmb || rmb || alt_lmb {
                self.yaw_rad -= dx * 0.0052;
                self.pitch_rad = (self.pitch_rad - dy * 0.0052).clamp(-1.46, 0.25);

                if rmb {
                    let fwd = (self.focus - self.eye()).normalize_or_zero();
                    let right = fwd.cross(Vec3::Y).normalize_or_zero();
                    let mut move_v = Vec3::ZERO;
                    if ctx.is_key_down(KeyCode::KeyW) {
                        move_v += fwd;
                    }
                    if ctx.is_key_down(KeyCode::KeyS) {
                        move_v -= fwd;
                    }
                    if ctx.is_key_down(KeyCode::KeyD) {
                        move_v += right;
                    }
                    if ctx.is_key_down(KeyCode::KeyA) {
                        move_v -= right;
                    }
                    if ctx.is_key_down(KeyCode::KeyE) {
                        move_v += Vec3::Y;
                    }
                    if ctx.is_key_down(KeyCode::KeyQ) {
                        move_v -= Vec3::Y;
                    }
                    if move_v.length_sq() > 1e-4 {
                        let spd = if shift { 18.0 } else { 8.5 };
                        let step = move_v.normalize_or_zero() * (spd * dt);
                        self.focus += step;
                        self.desired_focus += step;
                    }
                }
            }

            let wheel = ctx.scroll_delta();
            if wheel.abs() > 0.001 {
                let factor = (1.0 - wheel * 0.11).clamp(0.65, 1.45);
                self.desired_distance = (self.desired_distance * factor).clamp(2.2, 85.0);
            }
        }

        let smooth = (1.0 - (-dt * 18.0).exp()).clamp(0.0, 1.0);
        self.focus = self.focus.lerp(self.desired_focus, smooth);
        self.distance += (self.desired_distance - self.distance) * smooth;

        ctx.environment.camera_eye = self.eye();
        ctx.environment.camera_target = self.focus;
    }
}

/// Ray-intersects the `y = 0` ground plane from `screen_px` to position newly added objects or sculpt brushes.
#[must_use]
pub fn intersect_ground_plane(ctx: &EngineContext, screen_px: Vec2, fallback: Vec3) -> Vec3 {
    let ray = ctx.screen_ray(screen_px);
    if ray.direction.y.abs() > 1.0e-3 {
        let t = -ray.origin.y / ray.direction.y;
        if (0.5..85.0).contains(&t) {
            let p = ray.origin + ray.direction * t;
            return Vec3::new((p.x * 4.0).round() * 0.25, 0.0, (p.z * 4.0).round() * 0.25);
        }
    }
    Vec3::new(fallback.x, 0.0, fallback.z)
}

/// Unsnapped smooth `y = 0` ground intersection for continuous terrain sculpting strokes.
#[must_use]
pub fn intersect_ground_smooth(ctx: &EngineContext, screen_px: Vec2) -> Option<Vec3> {
    let ray = ctx.screen_ray(screen_px);
    if ray.direction.y.abs() > 1.0e-3 {
        let t = -ray.origin.y / ray.direction.y;
        if (0.3..95.0).contains(&t) {
            return Some(ray.origin + ray.direction * t);
        }
    }
    None
}

/// Ray-picks the closest visible [`EditorObject`] bounding box under `screen_px`.
#[must_use]
pub fn pick_object_at_screen(
    ctx: &EngineContext,
    objects: &[EditorObject],
    screen_px: Vec2,
) -> Option<u64> {
    let ray: ViewportRay = ctx.screen_ray(screen_px);
    let mut best: Option<(f32, u64)> = None;

    for obj in objects {
        if !obj.visible {
            continue;
        }
        let half = Vec3::new(
            (obj.scale.x * 0.5).max(0.28),
            (obj.scale.y * 0.5).max(0.28),
            (obj.scale.z * 0.5).max(0.28),
        );
        if let Some(t) = ray_aabb_hit(
            ray.origin,
            ray.direction,
            obj.position - half,
            obj.position + half,
        ) {
            if best.is_none_or(|(bt, _)| t < bt) {
                best = Some((t, obj.uid));
            }
        }
    }
    best.map(|(_, uid)| uid)
}

/// Collects all visible object `uid`s whose projected 3D centers fall inside `marquee_rect`.
#[must_use]
pub fn pick_objects_in_marquee(
    ctx: &EngineContext,
    objects: &[EditorObject],
    marquee_rect: Rect,
) -> Vec<u64> {
    let mut hits = Vec::new();
    for obj in objects {
        if !obj.visible || obj.name == "Courtyard_Floor" || obj.name == "Ground_Floor" {
            continue;
        }
        if let Some(sp) = ctx.world_to_screen(obj.position) {
            if sp.x >= marquee_rect.x
                && sp.x <= marquee_rect.x + marquee_rect.width
                && sp.y >= marquee_rect.y
                && sp.y <= marquee_rect.y + marquee_rect.height
            {
                hits.push(obj.uid);
            }
        }
    }
    hits
}

fn ray_aabb_hit(orig: Vec3, dir: Vec3, min_b: Vec3, max_b: Vec3) -> Option<f32> {
    let mut tmin = 0.05_f32;
    let mut tmax = 250.0_f32;
    for axis in 0..3 {
        let (o, d, lo, hi) = match axis {
            0 => (orig.x, dir.x, min_b.x, max_b.x),
            1 => (orig.y, dir.y, min_b.y, max_b.y),
            _ => (orig.z, dir.z, min_b.z, max_b.z),
        };
        if d.abs() < 1.0e-6 {
            if o < lo || o > hi {
                return None;
            }
        } else {
            let inv = 1.0 / d;
            let mut t1 = (lo - o) * inv;
            let mut t2 = (hi - o) * inv;
            if t1 > t2 {
                std::mem::swap(&mut t1, &mut t2);
            }
            tmin = tmin.max(t1);
            tmax = tmax.min(t2);
            if tmin > tmax {
                return None;
            }
        }
    }
    Some(tmin)
}

/// Draws 3D viewport ground grid, hierarchy relationship lines, multi-selection rings, interactive
/// `X/Y/Z` gizmo arrows, and top-right orientation compass into `UiLayer::Underlay`.
#[allow(clippy::too_many_lines, clippy::too_many_arguments)]
pub fn draw_viewport_gizmos_and_compass(
    ctx: &EngineContext,
    ui: &mut ImmediateUi,
    viewport_rect: Rect,
    all_objects: &[EditorObject],
    selected: Option<&EditorObject>,
    multi_selected: &[u64],
    active_modal: Option<&ModalTransformOp>,
    cam: &mut EditorOrbitCamera,
) -> Option<TransformAxisLock> {
    ui.push_clip(viewport_rect);

    // 1. Subtle 3D world reference grid (`-8..=8 m` every `2 m`):
    let grid_col = Color::rgba8(90, 102, 126, 48);
    for i in -4..=4 {
        let c = (i * 2) as f32;
        if let (Some(a), Some(b)) = (
            ctx.world_to_screen(Vec3::new(c, 0.01, -8.0)),
            ctx.world_to_screen(Vec3::new(c, 0.01, 8.0)),
        ) {
            ui.draw_line(
                UiLayer::Underlay,
                a,
                b,
                1.0,
                if i == 0 {
                    Color::rgba8(77, 148, 255, 115)
                } else {
                    grid_col
                },
            );
        }
        if let (Some(a), Some(b)) = (
            ctx.world_to_screen(Vec3::new(-8.0, 0.01, c)),
            ctx.world_to_screen(Vec3::new(8.0, 0.01, c)),
        ) {
            ui.draw_line(
                UiLayer::Underlay,
                a,
                b,
                1.0,
                if i == 0 {
                    Color::rgba8(224, 84, 84, 115)
                } else {
                    grid_col
                },
            );
        }
    }

    // 2. Parent -> Child hierarchy relationship lines + Multi-Selection badges:
    for obj in all_objects {
        if !obj.visible {
            continue;
        }
        if let Some(pid) = obj.parent_uid {
            if let Some(parent) = all_objects.iter().find(|p| p.uid == pid && p.visible) {
                if let (Some(pa), Some(pb)) = (
                    ctx.world_to_screen(parent.position),
                    ctx.world_to_screen(obj.position),
                ) {
                    ui.draw_line(
                        UiLayer::Underlay,
                        pa,
                        pb,
                        1.4,
                        Color::rgba8(214, 167, 79, 145),
                    );
                }
            }
        }
        if multi_selected.contains(&obj.uid) {
            if let Some(sp) = ctx.world_to_screen(obj.position) {
                ui.draw_rect_stroke(
                    UiLayer::Underlay,
                    Rect::new(sp.x - 9.0, sp.y - 9.0, 18.0, 18.0),
                    4.0,
                    1.6,
                    ui.theme.accent_gold,
                );
            }
        }
    }

    // 3. Selected object 3D axis gizmo + modal infinite laser guide line:
    let mut clicked_gizmo_axis = None;
    if let Some(obj) = selected {
        if let Some(origin_px) = ctx.world_to_screen(obj.position) {
            let dist = (ctx.environment.camera_eye - obj.position)
                .length()
                .max(1.5);
            let axis_len = (dist * 0.14).clamp(0.8, 3.2);
            let axes = [
                (TransformAxisLock::AxisX, Vec3::X, ui.theme.axis_x),
                (TransformAxisLock::AxisY, Vec3::Y, ui.theme.axis_y),
                (TransformAxisLock::AxisZ, Vec3::Z, ui.theme.axis_z),
            ];

            if let Some(m) = active_modal {
                if let Some(u) = m.axis.unit_vec() {
                    let col = match m.axis {
                        TransformAxisLock::AxisX => ui.theme.axis_x,
                        TransformAxisLock::AxisY => ui.theme.axis_y,
                        _ => ui.theme.axis_z,
                    };
                    if let (Some(p0), Some(p1)) = (
                        ctx.world_to_screen(obj.position - u * 25.0),
                        ctx.world_to_screen(obj.position + u * 25.0),
                    ) {
                        ui.draw_line(UiLayer::Underlay, p0, p1, 1.6, col);
                    }
                }
            }

            let cursor = ui.input().cursor_px;
            for (lock, dir, col) in axes {
                if let Some(tip_px) = ctx.world_to_screen(obj.position + dir * axis_len) {
                    let d_tip = (cursor - tip_px).length();
                    let hot = active_modal.is_none() && !ui.wants_pointer() && d_tip <= 13.0;
                    ui.draw_line(
                        UiLayer::Underlay,
                        origin_px,
                        tip_px,
                        if hot { 3.4 } else { 2.4 },
                        if hot { Color::WHITE } else { col },
                    );
                    ui.draw_circle(UiLayer::Underlay, tip_px, if hot { 6.5 } else { 5.0 }, col);
                    if hot && ui.input().lmb_just_pressed {
                        clicked_gizmo_axis = Some(lock);
                    }
                }
            }
            ui.draw_circle(UiLayer::Underlay, origin_px, 4.5, Color::WHITE);
        }
    }

    // 4. Top-right 3D Orientation Compass (clickable to snap Front / Right / Top!):
    let comp_c = Vec2::new(
        viewport_rect.x + viewport_rect.width - 46.0,
        viewport_rect.y + 46.0,
    );
    ui.draw_circle(
        UiLayer::Underlay,
        comp_c,
        32.0,
        Color::rgba8(20, 23, 30, 185),
    );
    let fwd = (cam.focus - cam.eye()).normalize_or_zero();
    let right = fwd.cross(Vec3::Y).normalize_or_zero();
    let up = right.cross(fwd).normalize_or_zero();
    for (dir, col, snap_yaw, snap_pitch) in [
        (
            Vec3::X,
            ui.theme.axis_x,
            std::f32::consts::FRAC_PI_2,
            -0.08_f32,
        ),
        (Vec3::Y, ui.theme.axis_y, 0.0_f32, -1.42_f32),
        (Vec3::Z, ui.theme.axis_z, 0.0_f32, -0.08_f32),
    ] {
        let sx = dir.dot(right) * 23.0;
        let sy = -dir.dot(up) * 23.0;
        let tip = comp_c + Vec2::new(sx, sy);
        ui.draw_line(UiLayer::Underlay, comp_c, tip, 2.0, col);
        ui.draw_circle(UiLayer::Underlay, tip, 5.5, col);
        if (ui.input().cursor_px - tip).length() <= 8.5 && ui.input().lmb_just_pressed {
            cam.yaw_rad = snap_yaw;
            cam.pitch_rad = snap_pitch;
        }
    }

    ui.pop_clip();
    clicked_gizmo_axis
}

/// Steps active modal `G / R / S` or 3D gizmo handle drag across all `affected_uids`
/// (`multi_selected` + parented children!), committing to Undo on `LMB/Enter` or restoring cleanly on `RMB/Esc`.
#[allow(clippy::too_many_lines)]
pub fn step_modal_transform(
    ctx: &mut EngineContext,
    modal: &mut Option<ModalTransformOp>,
    objects: &mut Vec<EditorObject>,
    undo: &mut EditorUndoStack,
    snap_enabled: bool,
) -> Option<&'static str> {
    let m = modal.as_mut()?;

    for (key, lock) in [
        (KeyCode::KeyX, TransformAxisLock::AxisX),
        (KeyCode::KeyY, TransformAxisLock::AxisY),
        (KeyCode::KeyZ, TransformAxisLock::AxisZ),
    ] {
        if ctx.key_just_pressed(key) {
            m.axis = if m.axis == lock {
                TransformAxisLock::FreeViewPlane
            } else {
                lock
            };
        }
    }

    // Cancel (`RMB` or `Escape`) -> restore exact pre-modal snapshot for ALL affected objects!
    if ctx.mouse_just_pressed(MouseButton::Right) || ctx.key_just_pressed(KeyCode::Escape) {
        objects.clone_from(&m.initial_objects);
        for obj in objects.iter() {
            obj.sync_to_engine(ctx);
        }
        *modal = None;
        return Some("Transform cancelled");
    }

    let cursor = ctx.mouse_pos();
    let delta_px = cursor - m.start_cursor_px;
    let fine = if ctx.is_key_down(KeyCode::ShiftLeft) || ctx.is_key_down(KeyCode::ShiftRight) {
        0.15
    } else {
        1.0
    };
    let snap = snap_enabled
        || ctx.is_key_down(KeyCode::ControlLeft)
        || ctx.is_key_down(KeyCode::ControlRight);

    let cam_dist = (ctx.environment.camera_eye - m.pivot_pos).length().max(1.5);
    let world_per_px = cam_dist * 0.0020 * fine;
    let fwd = (ctx.environment.camera_target - ctx.environment.camera_eye).normalize_or_zero();
    let right = fwd.cross(Vec3::Y).normalize_or_zero();
    let up = right.cross(fwd).normalize_or_zero();

    for &uid in &m.affected_uids {
        let Some(init) = m.initial_objects.iter().find(|o| o.uid == uid) else {
            continue;
        };
        let Some(dst) = objects.iter_mut().find(|o| o.uid == uid) else {
            continue;
        };
        match m.tool {
            ActiveGizmoTool::Move => {
                let raw_move =
                    right * (delta_px.x * world_per_px) - up * (delta_px.y * world_per_px);
                let mut constrained = if let Some(ax) = m.axis.unit_vec() {
                    let screen_ax = ctx
                        .world_to_screen(m.pivot_pos + ax)
                        .zip(ctx.world_to_screen(m.pivot_pos))
                        .map_or(Vec2::new(1.0, 0.0), |(b, a)| (b - a).normalize_or_zero());
                    ax * (delta_px.dot(screen_ax) * world_per_px * 1.35)
                } else {
                    raw_move
                };
                if snap {
                    constrained = Vec3::new(
                        (constrained.x * 4.0).round() * 0.25,
                        (constrained.y * 4.0).round() * 0.25,
                        (constrained.z * 4.0).round() * 0.25,
                    );
                }
                dst.position = init.position + constrained;
            }
            ActiveGizmoTool::Rotate => {
                let mut deg = delta_px.x * 0.45 * fine;
                if snap {
                    deg = (deg / 15.0).round() * 15.0;
                }
                let rad = deg.to_radians();
                let rot_q = match m.axis {
                    TransformAxisLock::AxisX => Quat::from_axis_angle(Vec3::X, rad),
                    TransformAxisLock::AxisZ => Quat::from_axis_angle(Vec3::Z, rad),
                    _ => Quat::from_rotation_y(rad),
                };
                // Orbit followers/children cleanly around `pivot_pos`!
                let rel = init.position - m.pivot_pos;
                dst.position = m.pivot_pos + rot_q * rel;
                dst.rotation_deg = init.rotation_deg;
                match m.axis {
                    TransformAxisLock::AxisX => dst.rotation_deg.x += deg,
                    TransformAxisLock::AxisZ => dst.rotation_deg.z += deg,
                    _ => dst.rotation_deg.y += deg,
                }
            }
            ActiveGizmoTool::Scale => {
                let mut factor = (1.0 + delta_px.x * 0.006 * fine).clamp(0.1, 25.0);
                if snap {
                    factor = (factor * 4.0).round() * 0.25;
                }
                let base = init.scale;
                dst.scale = match m.axis {
                    TransformAxisLock::AxisX => Vec3::new(base.x * factor, base.y, base.z),
                    TransformAxisLock::AxisY => Vec3::new(base.x, base.y * factor, base.z),
                    TransformAxisLock::AxisZ => Vec3::new(base.x, base.y, base.z * factor),
                    TransformAxisLock::FreeViewPlane => base * factor,
                };
                let rel = init.position - m.pivot_pos;
                dst.position = m.pivot_pos + rel * factor;
            }
        }
        dst.sync_to_engine(ctx);
    }

    let confirm = if m.from_gizmo_handle {
        !ctx.is_mouse_down(MouseButton::Left)
    } else {
        ctx.mouse_just_pressed(MouseButton::Left) || ctx.key_just_pressed(KeyCode::Enter)
    };
    if confirm {
        undo.record_discrete("Transform Selection", &m.initial_objects, Some(m.pivot_uid));
        *modal = None;
        return Some("Transform committed");
    }
    None
}
