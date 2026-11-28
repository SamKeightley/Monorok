//! Live In-Window `F12` Studio Inspector, 3D `W`/`E`/`R` Gizmo Ray-Dragger, `F11`/`F9` `PIE`
//! `WorldSnapshot` Pause/Restore, and CPU Frame-Time Flamebar HUD (`TOOL-003`..`TOOL-005`).

use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use monorok_core::{world_to_screen_px, GpuFrameTimings, Quat, Vec2, Vec3, ViewportRay};
#[cfg(feature = "ui")]
use monorok_core::{Color, Rect};
use monorok_ecs::{
    Entity, LocalTransform, Parent, PointLight, Renderable, SpotLight, Transform, World,
    WorldSnapshot,
};
use monorok_input::{KeyCode, MouseButton, RawInputState};
use monorok_scene::SceneEnvironment;

const MAX_OVERLAY_UNDO_HISTORY: usize = 64;

#[derive(Clone, Copy, Debug)]
struct EntityPropertyDiff {
    entity: Entity,
    before_transform: Option<Transform>,
    after_transform: Option<Transform>,
    before_local_transform: Option<LocalTransform>,
    after_local_transform: Option<LocalTransform>,
    before_point_intensity: Option<f32>,
    after_point_intensity: Option<f32>,
    before_spot_intensity: Option<f32>,
    after_spot_intensity: Option<f32>,
}

impl EntityPropertyDiff {
    fn snapshot_before(world: &World, entity: Entity) -> Self {
        let tr = world.transforms.get(entity).copied();
        let lt = world.local_transforms.get(entity).copied();
        let pi = world.point_lights.get(entity).map(|l| l.intensity_lumens);
        let si = world.spot_lights.get(entity).map(|l| l.intensity_lumens);
        Self {
            entity,
            before_transform: tr,
            after_transform: tr,
            before_local_transform: lt,
            after_local_transform: lt,
            before_point_intensity: pi,
            after_point_intensity: pi,
            before_spot_intensity: si,
            after_spot_intensity: si,
        }
    }

    fn capture_after(&mut self, world: &World) -> bool {
        self.after_transform = world.transforms.get(self.entity).copied();
        self.after_local_transform = world.local_transforms.get(self.entity).copied();
        self.after_point_intensity = world
            .point_lights
            .get(self.entity)
            .map(|l| l.intensity_lumens);
        self.after_spot_intensity = world
            .spot_lights
            .get(self.entity)
            .map(|l| l.intensity_lumens);
        self.before_transform != self.after_transform
            || self.before_local_transform != self.after_local_transform
            || self.before_point_intensity != self.after_point_intensity
            || self.before_spot_intensity != self.after_spot_intensity
    }

    fn apply_state(&self, world: &mut World, use_after: bool) -> bool {
        if !world.is_alive(self.entity) {
            return false;
        }
        let tick = world.tick;
        let tr = if use_after {
            self.after_transform
        } else {
            self.before_transform
        };
        if let Some(t) = tr {
            world.transforms.insert_tracked(self.entity, t, tick);
            world
                .previous_transforms
                .insert(self.entity, monorok_ecs::PreviousTransform(t));
        }
        let lt = if use_after {
            self.after_local_transform
        } else {
            self.before_local_transform
        };
        if let Some(l) = lt {
            world.local_transforms.insert_tracked(self.entity, l, tick);
        }
        let pi = if use_after {
            self.after_point_intensity
        } else {
            self.before_point_intensity
        };
        if let (Some(val), Some(pl)) = (pi, world.point_lights.get_mut_tracked(self.entity, tick)) {
            pl.intensity_lumens = val;
        }
        let si = if use_after {
            self.after_spot_intensity
        } else {
            self.before_spot_intensity
        };
        if let (Some(val), Some(sl)) = (si, world.spot_lights.get_mut_tracked(self.entity, tick)) {
            sl.intensity_lumens = val;
        }
        true
    }
}

#[derive(Clone, Debug)]
struct DuplicatedEntityBundle {
    transform: Option<Transform>,
    local_transform: Option<LocalTransform>,
    parent: Option<Parent>,
    renderable: Option<Renderable>,
    point_light: Option<PointLight>,
    spot_light: Option<SpotLight>,
}

impl DuplicatedEntityBundle {
    fn capture_with_offset(world: &World, src: Entity, offset: Vec3) -> Self {
        let mut transform = world.transforms.get(src).copied();
        if let Some(ref mut tr) = transform {
            tr.position += offset;
        }
        let mut local_transform = world.local_transforms.get(src).copied();
        if let Some(ref mut lt) = local_transform {
            lt.0.position += offset;
        }
        Self {
            transform,
            local_transform,
            parent: world.parents.get(src).copied(),
            renderable: world.renderables.get(src).cloned(),
            point_light: world.point_lights.get(src).copied(),
            spot_light: world.spot_lights.get(src).copied(),
        }
    }

    fn spawn_into(&self, world: &mut World) -> Entity {
        let ent = world.spawn();
        let tick = world.tick;
        if let Some(tr) = self.transform {
            world.transforms.insert_tracked(ent, tr, tick);
            world
                .previous_transforms
                .insert(ent, monorok_ecs::PreviousTransform(tr));
        }
        if let Some(lt) = self.local_transform {
            world.local_transforms.insert_tracked(ent, lt, tick);
        }
        if let Some(par) = self.parent {
            if world.is_alive(par.0) {
                world.parents.insert_tracked(ent, par, tick);
            }
        }
        if let Some(ref r) = self.renderable {
            world.renderables.insert_tracked(ent, r.clone(), tick);
        }
        if let Some(pl) = self.point_light {
            world.point_lights.insert_tracked(ent, pl, tick);
        }
        if let Some(sl) = self.spot_light {
            world.spot_lights.insert_tracked(ent, sl, tick);
        }
        ent
    }
}

#[derive(Clone, Debug)]
enum OverlayUndoEntry {
    Modify(Vec<EntityPropertyDiff>),
    Duplicate(Vec<(Entity, DuplicatedEntityBundle)>),
}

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
    pub selected_entities: Vec<Entity>,
    pub hot_reloads_applied: u64,
    pub scenes_saved: u64,
    pub gpu_timings: GpuFrameTimings,
    gpu_hovered_entity: Option<(bool, Option<Entity>)>,
    scene_export_path: PathBuf,
    undo_stack: Vec<OverlayUndoEntry>,
    redo_stack: Vec<OverlayUndoEntry>,
    drag_start_diffs: Vec<EntityPropertyDiff>,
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
            selected_entities: Vec::new(),
            hot_reloads_applied: 0,
            scenes_saved: 0,
            gpu_timings: GpuFrameTimings::default(),
            gpu_hovered_entity: None,
            scene_export_path: PathBuf::from("live_studio_export.mrks"),
            undo_stack: Vec::new(),
            redo_stack: Vec::new(),
            drag_start_diffs: Vec::new(),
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

    /// Supplies the pixel-exact 1-pixel GPU `Visibility64` / `G-Buffer` entity under the cursor (`TOOL-003`).
    pub const fn set_gpu_hovered_entity(&mut self, entity: Option<Entity>) {
        self.gpu_hovered_entity = Some((true, entity));
    }

    /// Clears GPU cursor override so headless callers fall back to `ViewportRay` AABB picking.
    pub const fn clear_gpu_hovered_entity(&mut self) {
        self.gpu_hovered_entity = None;
    }

    fn sync_selection_from_primary_if_needed(&mut self, world: &World) {
        self.selected_entities.retain(|&e| world.is_alive(e));
        if let Some(sel) = self.selected_entity {
            if !world.is_alive(sel) {
                self.selected_entity = self.selected_entities.last().copied();
            } else if !self.selected_entities.contains(&sel) {
                self.selected_entities.push(sel);
            }
        } else if !self.selected_entities.is_empty() {
            self.selected_entity = self.selected_entities.last().copied();
        }
    }

    /// Clones all currently selected entities (`Transform` offset by `+0.25m X`, `LocalTransform`,
    /// `Parent`, `Renderable`, `PointLight`, `SpotLight`) and selects the newly spawned duplicates (`Ctrl+D`).
    pub fn duplicate_selected_entities(&mut self, world: &mut World) -> Vec<Entity> {
        self.commit_active_drag(world);
        self.sync_selection_from_primary_if_needed(world);
        if self.selected_entities.is_empty() {
            return Vec::new();
        }
        let offset = Vec3::new(0.25, 0.0, 0.0);
        let mut spawned_pairs = Vec::with_capacity(self.selected_entities.len());
        let mut new_sel = Vec::with_capacity(self.selected_entities.len());
        for &src in &self.selected_entities {
            if world.is_alive(src) {
                let bundle = DuplicatedEntityBundle::capture_with_offset(world, src, offset);
                let clone_ent = bundle.spawn_into(world);
                spawned_pairs.push((clone_ent, bundle));
                new_sel.push(clone_ent);
            }
        }
        if !spawned_pairs.is_empty() {
            self.selected_entities.clone_from(&new_sel);
            self.selected_entity = self.selected_entities.last().copied();
            self.push_undo_entry(OverlayUndoEntry::Duplicate(spawned_pairs));
        }
        new_sel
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

    #[must_use]
    pub fn undo_depth(&self) -> usize {
        self.undo_stack.len()
    }

    #[must_use]
    pub fn redo_depth(&self) -> usize {
        self.redo_stack.len()
    }

    /// Configures the `.mrks` file destination written when pressing `Ctrl+S` inside the `F12` HUD.
    pub fn set_scene_export_path(&mut self, path: impl Into<PathBuf>) {
        self.scene_export_path = path.into();
    }

    fn push_undo_entry(&mut self, entry: OverlayUndoEntry) {
        if self.undo_stack.len() >= MAX_OVERLAY_UNDO_HISTORY {
            self.undo_stack.remove(0);
        }
        self.undo_stack.push(entry);
        self.redo_stack.clear();
    }

    fn commit_active_drag(&mut self, world: &World) {
        if self.drag_start_diffs.is_empty() {
            return;
        }
        let mut diffs = std::mem::take(&mut self.drag_start_diffs);
        diffs.retain_mut(|d| d.capture_after(world));
        if !diffs.is_empty() {
            self.push_undo_entry(OverlayUndoEntry::Modify(diffs));
        }
    }

    /// Reverts the most recent gizmo drag, property scrub, or `Ctrl+D` duplication (`Ctrl+Z`).
    pub fn undo(&mut self, world: &mut World) -> bool {
        self.commit_active_drag(world);
        let Some(entry) = self.undo_stack.pop() else {
            return false;
        };
        let ok = match entry {
            OverlayUndoEntry::Modify(ref diffs) => {
                let mut any = false;
                for d in diffs {
                    any |= d.apply_state(world, false);
                }
                any
            }
            OverlayUndoEntry::Duplicate(ref pairs) => {
                let mut any = false;
                for &(ent, _) in pairs {
                    if world.despawn(ent) {
                        any = true;
                        self.selected_entities.retain(|&s| s != ent);
                    }
                }
                self.selected_entity = self.selected_entities.last().copied();
                any
            }
        };
        if ok {
            self.redo_stack.push(entry);
        }
        ok
    }

    /// Reapplies the most recently undone gizmo drag, property scrub, or `Ctrl+D` duplication (`Ctrl+Y`).
    pub fn redo(&mut self, world: &mut World) -> bool {
        let Some(mut entry) = self.redo_stack.pop() else {
            return false;
        };
        let ok = match entry {
            OverlayUndoEntry::Modify(ref diffs) => {
                let mut any = false;
                for d in diffs {
                    any |= d.apply_state(world, true);
                }
                any
            }
            OverlayUndoEntry::Duplicate(ref mut pairs) => {
                self.selected_entities.clear();
                for pair in pairs.iter_mut() {
                    let new_ent = pair.1.spawn_into(world);
                    pair.0 = new_ent;
                    self.selected_entities.push(new_ent);
                }
                self.selected_entity = self.selected_entities.last().copied();
                !pairs.is_empty()
            }
        };
        if ok {
            self.undo_stack.push(entry);
        }
        ok
    }

    /// Serializes all live ECS entities (preserving `Parent` hierarchy and `LocalTransform` / `Transform`)
    /// into deterministic Git-mergeable `.mrks` text (`SER-001`, `TOOL-003`).
    #[must_use]
    pub fn serialize_world_to_mrks(world: &World) -> String {
        let mut out = String::new();
        let _ = writeln!(out, "mrks_version = 1");
        let _ = writeln!(out, "scene_id = 1");
        let _ = writeln!(out, "scene_name = LiveStudioExport");
        let _ = writeln!(out, "asset_pack = runtime");
        for ent in world.entities() {
            let tr = world
                .local_transforms
                .get(ent)
                .map(|lt| lt.0)
                .or_else(|| world.transforms.get(ent).copied())
                .unwrap_or(Transform::IDENTITY);
            let p = tr.position;
            let q = tr.rotation;
            let s = tr.scale;
            let parent_id = world
                .parents
                .get(ent)
                .filter(|par| world.is_alive(par.0))
                .map_or(0u32, |par| par.0.index + 1);
            let active = world.renderables.get(ent).is_none_or(|r| r.visible);
            let node_id = ent.index + 1;
            let _ = writeln!(
                out,
                "node {} | parent={} | active={} | pos={:.4},{:.4},{:.4} | rot={:.4},{:.4},{:.4},{:.4} | scale={:.4},{:.4},{:.4} | name=entity_{}",
                node_id,
                parent_id,
                u8::from(active),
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
                ent.index
            );
        }
        out
    }

    /// Writes [`Self::serialize_world_to_mrks`] to `path` (`Ctrl+S`), returning the exported entity count.
    ///
    /// # Errors
    /// Returns an `io::Error` if writing `path` fails.
    pub fn export_world_to_mrks(&mut self, world: &World, path: &Path) -> std::io::Result<usize> {
        let text = Self::serialize_world_to_mrks(world);
        std::fs::write(path, text)?;
        self.scenes_saved += 1;
        Ok(world.entity_count())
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
                self.commit_active_drag(world);
                self.active_axis = LiveGizmoAxis::None;
            }
        }

        if !self.visible {
            self.prev_cursor_px =
                Vec2::new(raw_input.cursor_position.0, raw_input.cursor_position.1);
            return false;
        }

        let ctrl_down = raw_input.is_key_down(KeyCode::ControlLeft)
            || raw_input.is_key_down(KeyCode::ControlRight);
        let shift_down =
            raw_input.is_key_down(KeyCode::ShiftLeft) || raw_input.is_key_down(KeyCode::ShiftRight);
        self.sync_selection_from_primary_if_needed(world);

        if ctrl_down && raw_input.key_just_pressed(KeyCode::KeyZ) {
            let _ = self.undo(world);
        } else if ctrl_down && raw_input.key_just_pressed(KeyCode::KeyY) {
            let _ = self.redo(world);
        } else if ctrl_down && raw_input.key_just_pressed(KeyCode::KeyD) {
            let _ = self.duplicate_selected_entities(world);
        } else if ctrl_down && raw_input.key_just_pressed(KeyCode::KeyS) {
            let path = self.scene_export_path.clone();
            let _ = self.export_world_to_mrks(world, &path);
        }

        if raw_input.key_just_pressed(KeyCode::F11) {
            if !self.pie_paused && self.pie_checkpoint.is_none() {
                self.pie_checkpoint = Some(world.capture_snapshot());
            }
            self.pie_paused = !self.pie_paused;
        }
        if raw_input.key_just_pressed(KeyCode::F9) {
            self.drag_start_diffs.clear();
            let _ = self.restore_pie_checkpoint(world);
            self.sync_selection_from_primary_if_needed(world);
        }
        if !ctrl_down {
            if raw_input.key_just_pressed(KeyCode::KeyW) {
                self.gizmo_mode = LiveGizmoMode::Translate;
            } else if raw_input.key_just_pressed(KeyCode::KeyE) {
                self.gizmo_mode = LiveGizmoMode::Rotate;
            } else if raw_input.key_just_pressed(KeyCode::KeyR) {
                self.gizmo_mode = LiveGizmoMode::Scale;
            }
        }

        if !self.selected_entities.is_empty()
            && (raw_input.key_just_pressed(KeyCode::BracketLeft)
                || raw_input.key_just_pressed(KeyCode::BracketRight))
        {
            let grow = raw_input.key_just_pressed(KeyCode::BracketRight);
            let mut diffs: Vec<EntityPropertyDiff> = self
                .selected_entities
                .iter()
                .copied()
                .filter(|&e| world.is_alive(e))
                .map(|e| EntityPropertyDiff::snapshot_before(world, e))
                .collect();
            let tick = world.tick;
            for &sel in &self.selected_entities {
                if let Some(pl) = world.point_lights.get_mut_tracked(sel, tick) {
                    let factor = if grow { 1.15 } else { 0.85 };
                    pl.intensity_lumens = (pl.intensity_lumens * factor).clamp(0.05, 100_000.0);
                } else if let Some(sl) = world.spot_lights.get_mut_tracked(sel, tick) {
                    let factor = if grow { 1.15 } else { 0.85 };
                    sl.intensity_lumens = (sl.intensity_lumens * factor).clamp(0.05, 100_000.0);
                } else if let Some(tr) = world.transforms.get_mut_tracked(sel, tick) {
                    let factor = if grow { 1.10 } else { 0.90 };
                    tr.scale = Vec3::new(
                        (tr.scale.x * factor).max(0.05),
                        (tr.scale.y * factor).max(0.05),
                        (tr.scale.z * factor).max(0.05),
                    );
                    let updated = *tr;
                    world
                        .previous_transforms
                        .insert(sel, monorok_ecs::PreviousTransform(updated));
                }
            }
            diffs.retain_mut(|d| d.capture_after(world));
            if !diffs.is_empty() {
                self.push_undo_entry(OverlayUndoEntry::Modify(diffs));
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
                let picked = if let Some((true, gpu_pick)) = self.gpu_hovered_entity {
                    gpu_pick.filter(|&e| world.is_alive(e))
                } else {
                    let ray = ViewportRay::from_screen_px(
                        cursor,
                        vp,
                        env.camera_eye,
                        env.camera_target,
                        env.fov_y_degrees,
                    );
                    let mut best_t = f32::INFINITY;
                    let mut ray_picked = None;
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
                            if let Some(t) =
                                ray.intersect_aabb(tr.position - half, tr.position + half)
                            {
                                if t < best_t {
                                    best_t = t;
                                    ray_picked = Some(ent);
                                }
                            }
                        }
                    }
                    ray_picked
                };

                if shift_down {
                    if let Some(ent) = picked {
                        if let Some(pos) = self.selected_entities.iter().position(|&e| e == ent) {
                            self.selected_entities.remove(pos);
                        } else {
                            self.selected_entities.push(ent);
                        }
                        self.selected_entity = self.selected_entities.last().copied();
                    }
                } else {
                    self.selected_entities.clear();
                    if let Some(ent) = picked {
                        self.selected_entities.push(ent);
                    }
                    self.selected_entity = picked;
                }
            } else {
                self.active_axis = hit_axis;
                self.drag_start_diffs = self
                    .selected_entities
                    .iter()
                    .copied()
                    .filter(|&e| world.is_alive(e))
                    .map(|e| EntityPropertyDiff::snapshot_before(world, e))
                    .collect();
            }
        } else if !raw_input.is_mouse_down(MouseButton::Left) {
            self.commit_active_drag(world);
            self.active_axis = LiveGizmoAxis::None;
        } else if self.active_axis != LiveGizmoAxis::None && cursor_delta.length_sq() > 1e-4 {
            if let Some(anchor_sel) = self.selected_entity {
                if let Some(&anchor_tr) = world.transforms.get(anchor_sel) {
                    let axis_vec = self.active_axis.unit_vec();
                    let cam_dist = (anchor_tr.position - env.camera_eye).length().max(1.0);
                    let axis_len = (cam_dist * 0.18).clamp(0.6, 8.0);
                    let screen_dir = if let (Some(o_px), Some(t_px)) = (
                        world_to_screen_px(
                            anchor_tr.position,
                            vp,
                            env.camera_eye,
                            env.camera_target,
                            env.fov_y_degrees,
                        ),
                        world_to_screen_px(
                            anchor_tr.position + axis_vec * axis_len,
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
                    let tick = world.tick;

                    for &sel in &self.selected_entities {
                        let Some(&curr_tr) = world.transforms.get(sel) else {
                            continue;
                        };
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
                        world.transforms.insert_tracked(sel, next_tr, tick);
                        world
                            .previous_transforms
                            .insert(sel, monorok_ecs::PreviousTransform(next_tr));
                        if world.local_transforms.contains(sel) {
                            if let Some(Parent(p)) = world.parents.get(sel).copied() {
                                if let Some(p_tr) = world.transforms.get(p).copied() {
                                    let inv_rot = p_tr.rotation.conjugate();
                                    let rel_pos = inv_rot * (next_tr.position - p_tr.position);
                                    let safe_scale = Vec3::new(
                                        if p_tr.scale.x.abs() > 1e-5 {
                                            1.0 / p_tr.scale.x
                                        } else {
                                            1.0
                                        },
                                        if p_tr.scale.y.abs() > 1e-5 {
                                            1.0 / p_tr.scale.y
                                        } else {
                                            1.0
                                        },
                                        if p_tr.scale.z.abs() > 1e-5 {
                                            1.0 / p_tr.scale.z
                                        } else {
                                            1.0
                                        },
                                    );
                                    let next_local = Transform {
                                        position: rel_pos.component_mul(safe_scale),
                                        rotation: (inv_rot * next_tr.rotation).normalize(),
                                        scale: next_tr.scale.component_mul(safe_scale),
                                    };
                                    world.local_transforms.insert_tracked(
                                        sel,
                                        LocalTransform(next_local),
                                        tick,
                                    );
                                }
                            } else {
                                world.local_transforms.insert_tracked(
                                    sel,
                                    LocalTransform(next_tr),
                                    tick,
                                );
                            }
                        }
                    }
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

        for &co_sel in &self.selected_entities {
            if Some(co_sel) != self.selected_entity {
                if let Some(co_tr) = world.transforms.get(co_sel) {
                    if let Some(co_px) = world_to_screen_px(
                        co_tr.position,
                        vp,
                        env.camera_eye,
                        env.camera_target,
                        env.fov_y_degrees,
                    ) {
                        canvas.circle_stroke(co_px, 11.0, 1.5, Color::new(0.45, 0.86, 1.0, 0.88));
                    }
                }
            }
        }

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
                "GIZMO: {} | ENTS: {} | UNDO: {} | SAVED: {}",
                self.gizmo_mode.label(),
                world.entity_count(),
                self.undo_stack.len(),
                self.scenes_saved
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
    #[allow(clippy::too_many_lines)]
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

        // 4. Release mouse to commit gizmo drag into undo ring, test Ctrl+Z undo + Ctrl+Y redo + `[`/`]` scrub + `.mrks` export!
        input.begin_frame();
        input.release_mouse_button(MouseButton::Left);
        let _ = overlay.step_input_and_gizmos(&input, &mut world, &env, (800, 600), 0.016);
        assert_eq!(overlay.undo_depth(), 1);

        input.begin_frame();
        input.press_key(KeyCode::ControlLeft);
        input.press_key(KeyCode::KeyZ);
        let _ = overlay.step_input_and_gizmos(&input, &mut world, &env, (800, 600), 0.016);
        assert!(world.transforms.get(ent).unwrap().position.x.abs() < 1e-5);
        assert_eq!(overlay.redo_depth(), 1);

        input.begin_frame();
        input.release_key(KeyCode::KeyZ);
        input.press_key(KeyCode::KeyY);
        let _ = overlay.step_input_and_gizmos(&input, &mut world, &env, (800, 600), 0.016);
        assert!((world.transforms.get(ent).unwrap().position.x - dragged_x).abs() < 1e-5);
        input.release_key(KeyCode::KeyY);
        input.release_key(KeyCode::ControlLeft);

        // Live `[`/`]` property scrub scales `ent` and records a second undo entry!
        input.begin_frame();
        input.press_key(KeyCode::BracketRight);
        let _ = overlay.step_input_and_gizmos(&input, &mut world, &env, (800, 600), 0.016);
        assert!(world.transforms.get(ent).unwrap().scale.x > 1.05);
        assert_eq!(overlay.undo_depth(), 2);
        input.release_key(KeyCode::BracketRight);

        // Deterministic `.mrks` roundtrip check (`Ctrl+S` format)
        let mrks = LiveInspectorOverlay::serialize_world_to_mrks(&world);
        let parsed = monorok_scene::deserialize_scene_from_mrks(&mrks).unwrap();
        assert_eq!(parsed.nodes().len(), 2); // WorldRoot + `ent`

        // 5. Press F9 to roll back `WorldSnapshot` to `x == 0.0`!
        input.begin_frame();
        input.press_key(KeyCode::F9);
        let _ = overlay.step_input_and_gizmos(&input, &mut world, &env, (800, 600), 0.016);
        assert!(world.transforms.get(ent).unwrap().position.x.abs() < 1e-5);

        // 6. Verify 1-pixel GPU cursor pick override, `Shift+Click` multi-selection, multi-entity gizmo drag,
        //    and `Ctrl+D` live entity duplication with `Ctrl+Z` despawn / `Ctrl+Y` respawn!
        let ent2 = world.spawn();
        world
            .transforms
            .insert(ent2, Transform::from_xyz(-1.5, 0.0, -5.0));
        world.renderables.insert(
            ent2,
            Renderable {
                meshlet_asset_id: 0,
                material_slot: 0,
                cast_shadows: true,
                visible: true,
                culled: false,
            },
        );
        overlay.set_gpu_hovered_entity(Some(ent2));
        input.begin_frame();
        input.set_cursor_position(100.0, 300.0, 800, 600);
        input.press_key(KeyCode::ShiftLeft);
        input.press_mouse_button(MouseButton::Left);
        let _ = overlay.step_input_and_gizmos(&input, &mut world, &env, (800, 600), 0.016);
        assert_eq!(overlay.selected_entities.len(), 2);
        input.release_mouse_button(MouseButton::Left);
        input.release_key(KeyCode::ShiftLeft);
        overlay.clear_gpu_hovered_entity();

        // Ctrl+D duplicates both selected entities (+2 entities) and selects the clones!
        let count_before_dup = world.entity_count();
        input.begin_frame();
        input.press_key(KeyCode::ControlLeft);
        input.press_key(KeyCode::KeyD);
        let _ = overlay.step_input_and_gizmos(&input, &mut world, &env, (800, 600), 0.016);
        assert_eq!(world.entity_count(), count_before_dup + 2);
        assert_eq!(overlay.selected_entities.len(), 2);
        input.release_key(KeyCode::KeyD);

        // Ctrl+Z despawns both duplicated entities; Ctrl+Y respawns them!
        input.begin_frame();
        input.press_key(KeyCode::KeyZ);
        let _ = overlay.step_input_and_gizmos(&input, &mut world, &env, (800, 600), 0.016);
        assert_eq!(world.entity_count(), count_before_dup);
        input.release_key(KeyCode::KeyZ);

        input.begin_frame();
        input.press_key(KeyCode::KeyY);
        let _ = overlay.step_input_and_gizmos(&input, &mut world, &env, (800, 600), 0.016);
        assert_eq!(world.entity_count(), count_before_dup + 2);
    }
}
