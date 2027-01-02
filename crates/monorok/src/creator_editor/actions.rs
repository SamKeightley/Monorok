use std::path::PathBuf;

use monorok_core::{Color, Rect, Vec2, Vec3};
use monorok_input::{KeyCode, MouseButton};

#[cfg(feature = "audio")]
use crate::AudioClipId;
use crate::EngineContext;

use super::{
    expand_with_descendants, export_editor_scene_mrks, gizmo_modal, would_create_parent_cycle,
    ActiveGizmoTool, CreatorEditor, GameplayRole, MeshPrimitiveKind, ModalTransformOp,
    PendingPlayDiff, PlayInEditorSession, TransformAxisLock, CMD_ADD_BOUNCER, CMD_ADD_CRATE,
    CMD_ADD_GOAL_ORB, CMD_ADD_PILLAR, CMD_ADD_PLATFORM, CMD_ADD_POINT_LIGHT, CMD_ADD_SPAWN,
    CMD_ADD_SPHERE, CMD_CLEAR_PARENT, CMD_DELETE, CMD_DUPLICATE, CMD_FRAME_SELECTED,
    CMD_LOAD_SCENE, CMD_MAXIMIZE_VIEWPORT, CMD_NEW_EMPTY_SCENE, CMD_PARENT_SELECTION, CMD_REDO,
    CMD_SAVE_SCENE, CMD_TOGGLE_PIE, CMD_TOGGLE_SCULPT, CMD_UNDO,
};

impl CreatorEditor {
    #[allow(clippy::too_many_lines)]
    pub fn execute_command(&mut self, ctx: &mut EngineContext, cmd_id: usize, drop_pos: Vec3) {
        match cmd_id {
            CMD_ADD_PLATFORM | CMD_ADD_CRATE | CMD_ADD_SPHERE | CMD_ADD_PILLAR
            | CMD_ADD_BOUNCER | CMD_ADD_GOAL_ORB | CMD_ADD_POINT_LIGHT | CMD_ADD_SPAWN => {
                if self.pie_session.is_some() {
                    return;
                }
                self.undo
                    .record_discrete("Add Object", &self.objects, self.selected_uid);
                let n = self.next_uid;
                let uid = match cmd_id {
                    CMD_ADD_PLATFORM => self.spawn_editor_object(
                        ctx,
                        format!("Platform_{n}"),
                        MeshPrimitiveKind::Cube,
                        GameplayRole::StaticCollider,
                        drop_pos + Vec3::Y * 0.25,
                        Vec3::new(2.8, 0.5, 2.8),
                        [0.32, 0.36, 0.44],
                        0.15,
                        0.34,
                    ),
                    CMD_ADD_CRATE => self.spawn_editor_object(
                        ctx,
                        format!("Physics_Crate_{n}"),
                        MeshPrimitiveKind::Cube,
                        GameplayRole::DynamicRigidBody,
                        drop_pos + Vec3::Y * 0.475,
                        Vec3::splat(0.95),
                        [0.91, 0.38, 0.18],
                        0.20,
                        0.38,
                    ),
                    CMD_ADD_SPHERE => self.spawn_editor_object(
                        ctx,
                        format!("Physics_Sphere_{n}"),
                        MeshPrimitiveKind::Sphere,
                        GameplayRole::DynamicRigidBody,
                        drop_pos + Vec3::Y * 0.50,
                        Vec3::splat(1.0),
                        [0.28, 0.62, 0.96],
                        0.35,
                        0.20,
                    ),
                    CMD_ADD_PILLAR => self.spawn_editor_object(
                        ctx,
                        format!("Column_{n}"),
                        MeshPrimitiveKind::Cylinder,
                        GameplayRole::StaticCollider,
                        drop_pos + Vec3::Y * 1.25,
                        Vec3::new(0.85, 2.5, 0.85),
                        [0.72, 0.74, 0.78],
                        0.12,
                        0.42,
                    ),
                    CMD_ADD_BOUNCER => self.spawn_editor_object(
                        ctx,
                        format!("Bouncy_Pad_{n}"),
                        MeshPrimitiveKind::Cylinder,
                        GameplayRole::BouncyPad,
                        drop_pos + Vec3::Y * 0.18,
                        Vec3::new(1.8, 0.36, 1.8),
                        [0.72, 0.38, 0.96],
                        0.30,
                        0.20,
                    ),
                    CMD_ADD_GOAL_ORB => self.spawn_editor_object(
                        ctx,
                        format!("Goal_Orb_{n}"),
                        MeshPrimitiveKind::Sphere,
                        GameplayRole::GoalOrb,
                        drop_pos + Vec3::Y * 1.1,
                        Vec3::splat(0.75),
                        [0.95, 0.76, 0.26],
                        0.92,
                        0.12,
                    ),
                    CMD_ADD_POINT_LIGHT => self.spawn_editor_object(
                        ctx,
                        format!("Point_Light_{n}"),
                        MeshPrimitiveKind::Sphere,
                        GameplayRole::PointLightNode,
                        drop_pos + Vec3::Y * 2.8,
                        Vec3::splat(0.36),
                        [1.0, 0.84, 0.55],
                        0.10,
                        0.15,
                    ),
                    _ => self.spawn_editor_object(
                        ctx,
                        format!("Player_Spawn_{n}"),
                        MeshPrimitiveKind::Cylinder,
                        GameplayRole::PlayerSpawn,
                        drop_pos + Vec3::Y * 0.08,
                        Vec3::new(1.6, 0.16, 1.6),
                        [0.22, 0.76, 0.66],
                        0.35,
                        0.24,
                    ),
                };
                if let Some(added) = self.objects.iter().find(|o| o.uid == uid) {
                    self.ui
                        .push_toast(format!("Added {}", added.name), self.ui.theme.accent_teal);
                }
                #[cfg(feature = "audio")]
                ctx.play_sfx_3d(AudioClipId::MODAL_STONE, drop_pos, Vec3::ZERO, -4.5);
            }
            CMD_TOGGLE_PIE => {
                if let Some(pie) = self.pie_session.take() {
                    // Capture simulated positions before restoring so Keep-From-Play can cherry-pick!
                    let mut moved_uids = Vec::new();
                    for obj in &self.objects {
                        if let Some(sim_tr) = ctx.world.transforms.get(obj.entity) {
                            if sim_tr.position.distance(obj.position) > 0.02 {
                                moved_uids.push((obj.uid, sim_tr.position));
                            }
                        }
                    }
                    pie.stop_and_restore(ctx, &mut self.objects, &mut self.camera);
                    self.vnext.pending_play_diff = if moved_uids.is_empty() {
                        None
                    } else {
                        Some(PendingPlayDiff { moved_uids })
                    };
                    self.ui.push_toast(
                        "Stopped Playtest — Scene Restored Bit-Exact (Keep-From-Play Ready)",
                        self.ui.theme.accent_gold,
                    );
                } else {
                    self.modal_op = None;
                    self.vnext.pending_play_diff = None;
                    self.vnext.tpie_scrub_frame = 0;
                    let mu = self.surface_glazing.evaluate().effective_friction_mu;
                    let session = PlayInEditorSession::start(
                        ctx,
                        &self.objects,
                        self.camera,
                        self.meshes,
                        &self.sculpt,
                        mu,
                    );
                    self.pie_session = Some(session);
                    self.ui.push_toast(
                        "Playing! [WASD] Move [LMB] Ballistic Shot [G] Blast [Esc] Stop",
                        self.ui.theme.accent_teal,
                    );
                }
            }
            CMD_TOGGLE_SCULPT if self.pie_session.is_none() => {
                self.sculpt.enabled = !self.sculpt.enabled;
                if self.sculpt.enabled {
                    self.sculpt.ensure_spawned(ctx);
                    self.ui.push_toast(
                        "Sculpt Mode ON: LMB Raise/Smooth, Shift+LMB Carve",
                        self.ui.theme.accent_teal,
                    );
                } else {
                    self.ui
                        .push_toast("Object Mode Active", self.ui.theme.accent_gold);
                }
            }
            CMD_PARENT_SELECTION if self.pie_session.is_none() => {
                if let Some(active_parent) = self.selected_uid {
                    let followers: Vec<u64> = self
                        .multi_selected
                        .iter()
                        .copied()
                        .filter(|&id| {
                            id != active_parent
                                && !would_create_parent_cycle(&self.objects, id, active_parent)
                        })
                        .collect();
                    if followers.is_empty() {
                        self.ui.push_toast(
                            "Shift+Click child(ren) then active parent before Ctrl+P",
                            self.ui.theme.accent_ember,
                        );
                    } else {
                        self.undo.record_discrete(
                            "Parent Selection",
                            &self.objects,
                            self.selected_uid,
                        );
                        for obj in &mut self.objects {
                            if followers.contains(&obj.uid) {
                                obj.parent_uid = Some(active_parent);
                            }
                        }
                        self.ui.push_toast(
                            format!("Parented {} object(s) (Ctrl+P)", followers.len()),
                            self.ui.theme.accent_gold,
                        );
                    }
                }
            }
            CMD_CLEAR_PARENT if self.pie_session.is_none() => {
                let targets = if self.multi_selected.is_empty() {
                    self.selected_uid.into_iter().collect::<Vec<_>>()
                } else {
                    self.multi_selected.clone()
                };
                if !targets.is_empty() {
                    self.undo
                        .record_discrete("Clear Parent", &self.objects, self.selected_uid);
                    let mut cleared = 0usize;
                    for obj in &mut self.objects {
                        if targets.contains(&obj.uid) && obj.parent_uid.take().is_some() {
                            cleared += 1;
                        }
                    }
                    if cleared > 0 {
                        self.ui.push_toast(
                            format!("Unparented {cleared} object(s) (Alt+P)"),
                            self.ui.theme.accent_gold,
                        );
                    }
                }
            }
            CMD_DUPLICATE if self.pie_session.is_none() => {
                if let Some(src) = self
                    .selected_uid
                    .and_then(|id| self.objects.iter().find(|o| o.uid == id).cloned())
                {
                    let snap_before = self.objects.clone();
                    let new_uid = self.spawn_editor_object(
                        ctx,
                        format!("{}_Copy", src.name),
                        src.primitive,
                        src.role,
                        src.position + Vec3::new(1.05, 0.0, 0.0),
                        src.scale,
                        src.base_rgb,
                        src.metallic,
                        src.roughness,
                    );
                    if let Some(dst) = self.objects.iter_mut().find(|o| o.uid == new_uid) {
                        dst.parent_uid = src.parent_uid;
                        dst.rotation_deg = src.rotation_deg;
                        dst.clearcoat = src.clearcoat;
                        dst.emissive_strength = src.emissive_strength;
                        dst.mass_kg = src.mass_kg;
                        dst.bounciness = src.bounciness;
                        dst.light_lumens = src.light_lumens;
                        dst.behavior = src.behavior;
                        dst.behavior_speed = src.behavior_speed;
                        dst.behavior_amplitude = src.behavior_amplitude;
                        dst.sync_to_engine(ctx);
                    }
                    self.undo
                        .record_discrete("Duplicate Object", &snap_before, Some(src.uid));
                    self.begin_modal_op(
                        ctx,
                        ActiveGizmoTool::Move,
                        TransformAxisLock::FreeViewPlane,
                        false,
                    );
                    self.ui.push_toast(
                        "Duplicated -> Move & Click to Place",
                        self.ui.theme.accent_ember,
                    );
                }
            }
            CMD_DELETE if self.pie_session.is_none() => {
                let to_del = if self.multi_selected.len() > 1 {
                    self.multi_selected.clone()
                } else {
                    self.selected_uid.into_iter().collect()
                };
                if !to_del.is_empty() {
                    self.undo
                        .record_discrete("Delete Selection", &self.objects, self.selected_uid);
                    let mut count = 0usize;
                    self.objects.retain(|o| {
                        if to_del.contains(&o.uid) {
                            let _ = ctx.world.despawn(o.entity);
                            count += 1;
                            false
                        } else {
                            true
                        }
                    });
                    for o in &mut self.objects {
                        if o.parent_uid.is_some_and(|p| to_del.contains(&p)) {
                            o.parent_uid = None;
                        }
                    }
                    self.selected_uid = self.objects.last().map(|o| o.uid);
                    self.multi_selected = self.selected_uid.into_iter().collect();
                    self.ui.push_toast(
                        format!("Deleted {count} object(s) (Ctrl+Z to Undo)"),
                        self.ui.theme.accent_ember,
                    );
                }
            }
            CMD_FRAME_SELECTED => {
                if let Some(obj) = self
                    .selected_uid
                    .and_then(|id| self.objects.iter().find(|o| o.uid == id))
                {
                    self.camera.frame_target(obj.position, obj.scale);
                }
            }
            CMD_SAVE_SCENE => {
                match export_editor_scene_mrks(&self.objects, &self.scene_save_path) {
                    Ok(bytes) => {
                        self.asset_shelf.refresh_scene_files();
                        self.ui.push_toast(
                            format!("Saved {} ({} B)", self.scene_save_path.display(), bytes),
                            self.ui.theme.accent_teal,
                        );
                    }
                    Err(e) => self.ui.push_toast(format!("Save failed: {e}"), Color::RED),
                }
            }
            CMD_LOAD_SCENE if self.pie_session.is_none() => {
                let p = PathBuf::from(self.asset_shelf.custom_asset_path.trim());
                match self.load_scene_from_mrks(ctx, &p) {
                    Ok(n) => self.ui.push_toast(
                        format!("Loaded {n} nodes from {}", p.display()),
                        self.ui.theme.accent_teal,
                    ),
                    Err(e) => self.ui.push_toast(format!("Load failed: {e}"), Color::RED),
                }
            }
            CMD_NEW_EMPTY_SCENE if self.pie_session.is_none() => {
                self.undo
                    .record_discrete("New Empty Scene", &self.objects, self.selected_uid);
                for old in &self.objects {
                    let _ = ctx.world.despawn(old.entity);
                }
                self.objects.clear();
                let _ = self.spawn_editor_object(
                    ctx,
                    "Ground_Floor",
                    MeshPrimitiveKind::Cube,
                    GameplayRole::StaticCollider,
                    Vec3::new(0.0, -0.25, 0.0),
                    Vec3::new(20.0, 0.5, 20.0),
                    [0.24, 0.27, 0.33],
                    0.08,
                    0.28,
                );
                let _ = self.spawn_editor_object(
                    ctx,
                    "Player_Spawn",
                    MeshPrimitiveKind::Cylinder,
                    GameplayRole::PlayerSpawn,
                    Vec3::new(0.0, 0.08, 3.0),
                    Vec3::new(1.6, 0.16, 1.6),
                    [0.22, 0.76, 0.66],
                    0.35,
                    0.24,
                );
                self.ui
                    .push_toast("Created Clean Starter Floor", self.ui.theme.accent_gold);
            }
            CMD_MAXIMIZE_VIEWPORT => self.layout.toggle_maximize_viewport(),
            CMD_UNDO if self.pie_session.is_none() => {
                if let Some(prev) = self.undo.undo(&self.objects, self.selected_uid) {
                    let msg = format!("Undo: {}", prev.description);
                    self.restore_from_snapshot(ctx, prev.objects, prev.selected_uid);
                    self.ui.push_toast(msg, self.ui.theme.accent_gold);
                }
            }
            CMD_REDO if self.pie_session.is_none() => {
                if let Some(next) = self.undo.redo(&self.objects, self.selected_uid) {
                    let msg = format!("Redo: {}", next.description);
                    self.restore_from_snapshot(ctx, next.objects, next.selected_uid);
                    self.ui.push_toast(msg, self.ui.theme.accent_gold);
                }
            }
            _ => {}
        }
    }

    #[allow(clippy::too_many_lines)]
    pub(super) fn handle_shortcuts(&mut self, ctx: &mut EngineContext, vp_rect: Rect) {
        let ctrl = ctx.is_key_down(KeyCode::ControlLeft) || ctx.is_key_down(KeyCode::ControlRight);
        let shift = ctx.is_key_down(KeyCode::ShiftLeft) || ctx.is_key_down(KeyCode::ShiftRight);
        let alt = ctx.is_key_down(KeyCode::AltLeft) || ctx.is_key_down(KeyCode::AltRight);
        let drop_p = gizmo_modal::intersect_ground_plane(ctx, ctx.mouse_pos(), self.camera.focus);

        if ctx.key_just_pressed(KeyCode::F3) || (ctrl && ctx.key_just_pressed(KeyCode::KeyK)) {
            self.palette_open = !self.palette_open;
            self.palette_query.clear();
            self.palette_sel = 0;
            return;
        }
        if self.ui.wants_keyboard() {
            return;
        }

        if ctx.key_just_pressed(KeyCode::F5) {
            self.execute_command(ctx, CMD_TOGGLE_PIE, drop_p);
            return;
        }
        if let Some(ref mut pie) = self.pie_session {
            if ctx.key_just_pressed(KeyCode::Escape) {
                self.execute_command(ctx, CMD_TOGGLE_PIE, drop_p);
                return;
            }
            if ctx.key_just_pressed(KeyCode::F6) {
                pie.paused = !pie.paused;
            }
            return;
        }

        if ctrl && ctx.key_just_pressed(KeyCode::Space) {
            self.layout.toggle_maximize_viewport();
        } else if alt && ctx.key_just_pressed(KeyCode::KeyM) {
            self.vnext.multiverse_ab_active = !self.vnext.multiverse_ab_active;
            self.ui.push_toast(
                if self.vnext.multiverse_ab_active {
                    "Multiverse A/B Split-Viewport Enabled (Alt+M)"
                } else {
                    "Multiverse A/B Split-Viewport Disabled"
                },
                self.ui.theme.accent_teal,
            );
        } else if !ctrl && !alt && ctx.key_just_pressed(KeyCode::KeyV) {
            self.vnext.lens_mode = self.vnext.lens_mode.next();
            self.ui.push_toast(
                format!("Viewport Lens -> {}", self.vnext.lens_mode.label()),
                self.ui.theme.accent_blue_sky,
            );
        } else if ctrl && ctx.key_just_pressed(KeyCode::KeyP) {
            self.execute_command(ctx, CMD_PARENT_SELECTION, drop_p);
        } else if alt && ctx.key_just_pressed(KeyCode::KeyP) {
            self.execute_command(ctx, CMD_CLEAR_PARENT, drop_p);
        } else if ctrl && shift && ctx.key_just_pressed(KeyCode::KeyZ)
            || (ctrl && ctx.key_just_pressed(KeyCode::KeyY))
        {
            self.execute_command(ctx, CMD_REDO, drop_p);
        } else if ctrl && ctx.key_just_pressed(KeyCode::KeyZ) {
            self.execute_command(ctx, CMD_UNDO, drop_p);
        } else if ctrl && ctx.key_just_pressed(KeyCode::KeyS) {
            self.execute_command(ctx, CMD_SAVE_SCENE, drop_p);
        } else if (shift && ctx.key_just_pressed(KeyCode::KeyD))
            || (ctrl && ctx.key_just_pressed(KeyCode::KeyD))
        {
            self.execute_command(ctx, CMD_DUPLICATE, drop_p);
        } else if shift && ctx.key_just_pressed(KeyCode::KeyA) {
            let c = ctx.mouse_pos();
            let clamped = Vec2::new(
                c.x.clamp(vp_rect.x + 150.0, vp_rect.x + vp_rect.width - 150.0),
                c.y.clamp(vp_rect.y + 130.0, vp_rect.y + vp_rect.height - 130.0),
            );
            self.pie_menu_center = Some(clamped);
        } else if ctx.key_just_pressed(KeyCode::Tab) {
            self.execute_command(ctx, CMD_TOGGLE_SCULPT, drop_p);
        } else if self.modal_op.is_none() && !ctx.is_mouse_down(MouseButton::Right) {
            if ctx.key_just_pressed(KeyCode::Delete) || ctx.key_just_pressed(KeyCode::KeyX) {
                self.execute_command(ctx, CMD_DELETE, drop_p);
            } else if ctx.key_just_pressed(KeyCode::KeyF) {
                self.execute_command(ctx, CMD_FRAME_SELECTED, drop_p);
            } else if !self.sculpt.enabled && ctx.key_just_pressed(KeyCode::KeyW) {
                self.gizmo_tool = ActiveGizmoTool::Move;
            } else if !self.sculpt.enabled && ctx.key_just_pressed(KeyCode::KeyE) {
                self.gizmo_tool = ActiveGizmoTool::Rotate;
            } else if !self.sculpt.enabled && ctx.key_just_pressed(KeyCode::KeyG) {
                self.begin_modal_op(
                    ctx,
                    ActiveGizmoTool::Move,
                    TransformAxisLock::FreeViewPlane,
                    false,
                );
            } else if !self.sculpt.enabled && ctx.key_just_pressed(KeyCode::KeyR) {
                self.begin_modal_op(
                    ctx,
                    ActiveGizmoTool::Rotate,
                    TransformAxisLock::AxisY,
                    false,
                );
            } else if !self.sculpt.enabled && ctx.key_just_pressed(KeyCode::KeyS) {
                self.begin_modal_op(
                    ctx,
                    ActiveGizmoTool::Scale,
                    TransformAxisLock::FreeViewPlane,
                    false,
                );
            }
        }
    }

    pub(super) fn begin_modal_op(
        &mut self,
        ctx: &EngineContext,
        tool: ActiveGizmoTool,
        axis: TransformAxisLock,
        from_gizmo_handle: bool,
    ) {
        let Some(pivot_uid) = self.selected_uid else {
            return;
        };
        let Some(pivot_pos) = self
            .objects
            .iter()
            .find(|o| o.uid == pivot_uid)
            .map(|o| o.position)
        else {
            return;
        };
        let mut roots = self.multi_selected.clone();
        if !roots.contains(&pivot_uid) {
            roots.push(pivot_uid);
        }
        let affected_uids = expand_with_descendants(&self.objects, &roots);
        self.modal_op = Some(ModalTransformOp {
            tool,
            axis,
            start_cursor_px: ctx.mouse_pos(),
            pivot_uid,
            pivot_pos,
            affected_uids,
            initial_objects: self.objects.clone(),
            from_gizmo_handle,
        });
    }
}
