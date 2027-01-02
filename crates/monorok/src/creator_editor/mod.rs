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

use std::path::{Path, PathBuf};

use monorok_core::{ArtStyleMode, Color, PhysicalSubstance, Rect, Vec2, Vec3, WeatherMode};
use monorok_input::{KeyCode, MouseButton};
use monorok_scene::{
    CryogenicSurfaceGlazing, PluvialCanopyHydrology, RuntimeMaterialDesc, SubstrateThermalBacking,
    SynopticFrontTarget, SynopticWeatherFrontContinuum,
};
use monorok_sim::MarshallPalmerRainSpectrum;
use monorok_ui::{
    AreaSplitLayout, CommandPaletteEntry, ImmediateUi, PieSlice, StatusHint, UiLayer,
    WorkspaceRects,
};

#[cfg(feature = "audio")]
use crate::AudioClipId;
use crate::{EngineContext, Game};

/// Operator IDs shared across Toolbar buttons, Hotkeys, `Shift+A` Pie Menu, and `F3` Command Palette.
const CMD_ADD_PLATFORM: usize = 1;
const CMD_ADD_CRATE: usize = 2;
const CMD_ADD_SPHERE: usize = 3;
const CMD_ADD_PILLAR: usize = 4;
const CMD_ADD_BOUNCER: usize = 5;
const CMD_ADD_GOAL_ORB: usize = 6;
const CMD_ADD_POINT_LIGHT: usize = 7;
const CMD_ADD_SPAWN: usize = 8;
const CMD_TOGGLE_PIE: usize = 9;
const CMD_DUPLICATE: usize = 10;
const CMD_DELETE: usize = 11;
const CMD_FRAME_SELECTED: usize = 12;
const CMD_SAVE_SCENE: usize = 13;
const CMD_NEW_EMPTY_SCENE: usize = 14;
const CMD_MAXIMIZE_VIEWPORT: usize = 15;
const CMD_UNDO: usize = 16;
const CMD_REDO: usize = 17;
const CMD_PARENT_SELECTION: usize = 18;
const CMD_CLEAR_PARENT: usize = 19;
const CMD_LOAD_SCENE: usize = 20;
const CMD_TOGGLE_SCULPT: usize = 21;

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

impl CreatorEditor {
    /// Overrides the default `.mrks` save target (`scenes/creator_playground.mrks`).
    pub fn set_save_path(&mut self, path: impl Into<PathBuf>) {
        let p = path.into();
        self.asset_shelf.custom_asset_path = p.display().to_string();
        self.scene_save_path = p;
    }

    #[allow(clippy::too_many_arguments)]
    pub fn spawn_editor_object(
        &mut self,
        ctx: &mut EngineContext,
        name: impl Into<String>,
        primitive: MeshPrimitiveKind,
        role: GameplayRole,
        position: Vec3,
        scale: Vec3,
        rgb: [f32; 3],
        metallic: f32,
        roughness: f32,
    ) -> u64 {
        let uid = self.next_uid;
        self.next_uid += 1;
        let mesh_id = self.meshes.mesh_for(primitive);
        let mat_slot = ctx.assets.register_material(RuntimeMaterialDesc {
            base_color: [rgb[0], rgb[1], rgb[2], 1.0],
            metallic,
            roughness,
            ..RuntimeMaterialDesc::default()
        });
        let entity = ctx.spawn_mesh_with_material(position, scale, mesh_id, mat_slot);
        let emissive = match role {
            GameplayRole::GoalOrb => 1.8,
            GameplayRole::BouncyPad => 0.9,
            GameplayRole::PlayerSpawn => 0.7,
            GameplayRole::PointLightNode => 3.5,
            _ => 0.0,
        };
        let obj = EditorObject {
            uid,
            parent_uid: None,
            entity,
            name: name.into(),
            visible: true,
            primitive,
            custom_mesh_id: None,
            role,
            position,
            rotation_deg: Vec3::ZERO,
            scale,
            material_slot: mat_slot,
            base_rgb: rgb,
            metallic,
            roughness,
            clearcoat: if roughness < 0.25 { 0.5 } else { 0.05 },
            emissive_strength: emissive,
            mass_kg: 12.0,
            bounciness: if role == GameplayRole::BouncyPad {
                0.95
            } else if role == GameplayRole::DynamicRigidBody {
                0.06
            } else {
                0.15
            },
            spin_deg_s: if role == GameplayRole::GoalOrb {
                90.0
            } else {
                0.0
            },
            light_lumens: if role == GameplayRole::PointLightNode {
                1_600.0
            } else {
                0.0
            },
            light_range_m: 14.0,
            behavior: LuauBehaviorKind::None,
            behavior_speed: 1.0,
            behavior_amplitude: 1.2,
        };
        obj.sync_to_engine(ctx);
        self.objects.push(obj);
        self.selected_uid = Some(uid);
        self.multi_selected = vec![uid];
        uid
    }

    #[allow(clippy::too_many_lines)]
    fn build_starter_courtyard(&mut self, ctx: &mut EngineContext) {
        let _ = self.spawn_editor_object(
            ctx,
            "Courtyard_Floor",
            MeshPrimitiveKind::Cube,
            GameplayRole::StaticCollider,
            Vec3::new(0.0, -0.25, 0.0),
            Vec3::new(18.0, 0.5, 18.0),
            [0.24, 0.27, 0.33],
            0.08,
            0.28,
        );
        let _ = self.spawn_editor_object(
            ctx,
            "Player_Spawn_Pad",
            MeshPrimitiveKind::Cylinder,
            GameplayRole::PlayerSpawn,
            Vec3::new(0.0, 0.08, 5.2),
            Vec3::new(1.6, 0.16, 1.6),
            [0.22, 0.76, 0.66],
            0.35,
            0.24,
        );
        let _ = self.spawn_editor_object(
            ctx,
            "Bouncy_Launch_Pad",
            MeshPrimitiveKind::Cylinder,
            GameplayRole::BouncyPad,
            Vec3::new(-2.8, 0.18, 1.2),
            Vec3::new(1.8, 0.36, 1.8),
            [0.72, 0.38, 0.96],
            0.30,
            0.20,
        );
        let terrace_uid = self.spawn_editor_object(
            ctx,
            "Upper_Terrace",
            MeshPrimitiveKind::Cube,
            GameplayRole::StaticCollider,
            Vec3::new(-2.8, 2.4, -2.8),
            Vec3::new(3.6, 0.45, 3.6),
            [0.32, 0.36, 0.44],
            0.15,
            0.35,
        );
        // Grounded 2+1 physics crate pyramid (`y = 0.45` flush on floor, `y = 1.35` flush on top) —
        // zero air-drop bounce at `t = 0` and zero initial interpenetration!
        for (i, pos) in [
            Vec3::new(-0.55, 0.45, 0.2),
            Vec3::new(0.55, 0.45, 0.2),
            Vec3::new(0.0, 1.35, 0.2),
        ]
        .into_iter()
        .enumerate()
        {
            let _ = self.spawn_editor_object(
                ctx,
                format!("Physics_Crate_{}", i + 1),
                MeshPrimitiveKind::Cube,
                GameplayRole::DynamicRigidBody,
                pos,
                Vec3::splat(0.9),
                [0.91, 0.38, 0.18],
                0.20,
                0.38,
            );
        }
        let _ = self.spawn_editor_object(
            ctx,
            "Goal_Orb_Low",
            MeshPrimitiveKind::Sphere,
            GameplayRole::GoalOrb,
            Vec3::new(3.2, 1.15, 0.5),
            Vec3::splat(0.75),
            [0.95, 0.76, 0.26],
            0.92,
            0.12,
        );
        let orb_high = self.spawn_editor_object(
            ctx,
            "Goal_Orb_Terrace",
            MeshPrimitiveKind::Sphere,
            GameplayRole::GoalOrb,
            Vec3::new(-2.8, 3.55, -2.8),
            Vec3::splat(0.80),
            [0.95, 0.76, 0.26],
            0.92,
            0.12,
        );
        // Parent `Goal_Orb_Terrace` under `Upper_Terrace` out of the box so hierarchy lines & child G/R/S work immediately!
        if let Some(orb) = self.objects.iter_mut().find(|o| o.uid == orb_high) {
            orb.parent_uid = Some(terrace_uid);
        }
        let _ = self.spawn_editor_object(
            ctx,
            "Sanctuary_KeyLight",
            MeshPrimitiveKind::Sphere,
            GameplayRole::PointLightNode,
            Vec3::new(2.6, 4.2, 2.2),
            Vec3::splat(0.38),
            [1.0, 0.82, 0.54],
            0.10,
            0.15,
        );
        self.selected_uid = Some(5); // Select first Physics Crate!
        self.multi_selected = vec![5];
    }

    fn apply_atmosphere(&mut self, ctx: &mut EngineContext) {
        let az = self.sun_azimuth_deg.to_radians();
        let el = self.sun_elevation_deg.to_radians();
        ctx.environment.sun_direction =
            Vec3::new(az.cos() * el.cos(), -el.sin(), az.sin() * el.cos()).normalize_or_zero();

        // Advance `#72 SynopticWeatherFrontContinuum` & `#73 CryogenicSurfaceGlazing` toward selected front!
        let target_front = match self.weather_idx {
            1 => SynopticFrontTarget::WarmHumidOverrunning,
            2 => SynopticFrontTarget::SharpColdFrontSquall,
            3 => SynopticFrontTarget::ArcticPolarOutbreak,
            _ => SynopticFrontTarget::FairHighPressure,
        };
        let mut wx_rep = self.weather_continuum.evaluate();
        for _ in 0..8 {
            wx_rep = self.weather_continuum.step_toward_front(target_front, 45.0);
        }
        if self.weather_idx == 2 {
            self.surface_glazing.liquid_water_mm = 2.0;
            self.surface_glazing.glazed_ice_mm = 0.0;
            self.surface_glazing.surface_temp_kelvin = 281.0;
        } else if self.weather_idx == 3 {
            self.surface_glazing.liquid_water_mm = 1.6;
            for _ in 0..45 {
                let _ = self
                    .surface_glazing
                    .step_freeze_thaw(269.0, 0.1, 0.0, 6.0, 2.5, 60.0);
            }
        } else {
            self.surface_glazing.liquid_water_mm = 0.0;
            self.surface_glazing.glazed_ice_mm = 0.0;
            self.surface_glazing.snow_depth_mm = 0.0;
            self.surface_glazing.surface_temp_kelvin = 291.0;
        }

        ctx.environment.weather_mode = match self.weather_idx {
            1 => WeatherMode::GoldenHour,
            2 => WeatherMode::HeavyRain,
            3 => WeatherMode::SnowBlizzard,
            _ => WeatherMode::Clear,
        };
        ctx.environment.weather_intensity = if self.weather_idx == 0 {
            0.0
        } else {
            wx_rep.cloud_cover_0_1.max(0.72)
        };
        ctx.environment.art_style = match self.art_style_idx {
            1 => ArtStyleMode::PainterlyKuwahara,
            2 => ArtStyleMode::PhysicalCelInk,
            3 => ArtStyleMode::RetroBlueNoiseDither,
            _ => ArtStyleMode::Physical,
        };

        // Couple `#71 PluvialCanopyHydrology` Lekner porous wet darkening & `#73` ice glaze onto Courtyard Floor!
        let wet_sat = if self.weather_idx == 2 { 1.0 } else { 0.0 };
        let wet_look = PluvialCanopyHydrology::evaluate_wet_appearance(
            &PhysicalSubstance::REINFORCED_CONCRETE,
            wet_sat,
            self.surface_glazing.liquid_water_mm,
        );
        let glaze = self.surface_glazing.evaluate();
        if let Some(floor) = self
            .objects
            .iter_mut()
            .find(|o| o.name == "Courtyard_Floor")
        {
            floor.base_rgb = if self.weather_idx == 2 {
                [
                    wet_look.darkened_albedo_rgb[0] * 0.72,
                    wet_look.darkened_albedo_rgb[1] * 0.76,
                    wet_look.darkened_albedo_rgb[2] * 0.88,
                ]
            } else if self.weather_idx == 3 {
                [0.62, 0.70, 0.80]
            } else {
                [0.24, 0.27, 0.33]
            };
            floor.roughness = if self.weather_idx == 2 {
                wet_look.effective_roughness.clamp(0.06, 0.35)
            } else if self.weather_idx == 3 {
                0.08
            } else {
                0.28
            };
            floor.clearcoat = wet_look
                .clearcoat_water_film
                .max(glaze.specular_ice_glaze_0_1);
            floor.sync_to_engine(ctx);
        }
    }

    fn restore_from_snapshot(
        &mut self,
        ctx: &mut EngineContext,
        snap_objs: Vec<EditorObject>,
        sel: Option<u64>,
    ) {
        for old in &self.objects {
            let _ = ctx.world.despawn(old.entity);
        }
        self.objects.clear();
        for mut item in snap_objs {
            let mesh_id = item
                .custom_mesh_id
                .unwrap_or_else(|| self.meshes.mesh_for(item.primitive));
            item.entity = ctx.spawn_mesh_with_material(
                item.position,
                item.scale,
                mesh_id,
                item.material_slot,
            );
            item.sync_to_engine(ctx);
            self.objects.push(item);
        }
        self.selected_uid = sel;
        self.multi_selected = sel.into_iter().collect();
    }

    /// Loads a `.mrks` file from disk, replacing current scene objects (undoable with `Ctrl+Z`!).
    ///
    /// # Errors
    /// Returns a descriptive `String` if `path` cannot be read or contains no valid scene nodes.
    pub fn load_scene_from_mrks(
        &mut self,
        ctx: &mut EngineContext,
        path: &Path,
    ) -> Result<usize, String> {
        let imported = import_editor_scene_mrks(path)?;
        self.undo
            .record_discrete("Load .mrks Scene", &self.objects, self.selected_uid);
        for old in &self.objects {
            let _ = ctx.world.despawn(old.entity);
        }
        self.objects.clear();
        let mut max_uid = 1u64;
        for node in imported {
            max_uid = max_uid.max(node.uid + 1);
            let mesh_id = self.meshes.mesh_for(node.primitive);
            let mat_slot = ctx.assets.register_material(RuntimeMaterialDesc {
                base_color: [node.base_rgb[0], node.base_rgb[1], node.base_rgb[2], 1.0],
                metallic: node.metallic,
                roughness: node.roughness,
                ..RuntimeMaterialDesc::default()
            });
            let entity = ctx.spawn_mesh_with_material(node.position, node.scale, mesh_id, mat_slot);
            let obj = EditorObject {
                uid: node.uid,
                parent_uid: node.parent_uid,
                entity,
                name: node.name,
                visible: true,
                primitive: node.primitive,
                custom_mesh_id: None,
                role: node.role,
                position: node.position,
                rotation_deg: node.rotation_deg,
                scale: node.scale,
                material_slot: mat_slot,
                base_rgb: node.base_rgb,
                metallic: node.metallic,
                roughness: node.roughness,
                clearcoat: node.clearcoat,
                emissive_strength: node.emissive_strength,
                mass_kg: 12.0,
                bounciness: if node.role == GameplayRole::BouncyPad {
                    0.95
                } else {
                    0.06
                },
                spin_deg_s: if node.role == GameplayRole::GoalOrb {
                    90.0
                } else {
                    0.0
                },
                light_lumens: if node.role == GameplayRole::PointLightNode {
                    1_600.0
                } else {
                    0.0
                },
                light_range_m: 14.0,
                behavior: node.behavior,
                behavior_speed: node.behavior_speed,
                behavior_amplitude: node.behavior_amplitude,
            };
            obj.sync_to_engine(ctx);
            self.objects.push(obj);
        }
        self.next_uid = self.next_uid.max(max_uid);
        self.selected_uid = self.objects.last().map(|o| o.uid);
        self.multi_selected = self.selected_uid.into_iter().collect();
        Ok(self.objects.len())
    }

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
    fn handle_shortcuts(&mut self, ctx: &mut EngineContext, vp_rect: Rect) {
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

    fn begin_modal_op(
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

    #[allow(clippy::too_many_lines)]
    fn draw_top_bar(&mut self, ctx: &mut EngineContext, bar: Rect, center_drop: Vec3) {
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
    fn draw_left_outliner(&mut self, ctx: &mut EngineContext, rect: Rect) {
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
    fn draw_right_inspector(&mut self, ctx: &mut EngineContext, rect: Rect) {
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
    fn draw_bottom_shelf(&mut self, ctx: &mut EngineContext, rect: Rect, drop_pos: Vec3) {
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
    fn draw_overlays_and_status(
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Engine;

    #[test]
    fn creator_editor_supports_parenting_sculpting_mrks_roundtrip_and_zero_drift_pie() {
        let mut ctx = EngineContext::default();
        let mut editor = CreatorEditor::setup(&mut ctx);
        let initial_count = editor.objects.len();
        assert!(initial_count >= 8);

        // 1. Starter crates stay 100% motionless when untouched during Play-In-Editor (`F5`)!
        let crate1_init = editor
            .objects
            .iter()
            .find(|o| o.name == "Physics_Crate_1")
            .unwrap()
            .position;
        editor.execute_command(&mut ctx, CMD_TOGGLE_PIE, Vec3::ZERO);
        for _ in 0..30 {
            editor.update(&mut ctx, 1.0 / 60.0);
        }
        let crate1_live = ctx
            .world
            .transforms
            .get(
                editor
                    .objects
                    .iter()
                    .find(|o| o.name == "Physics_Crate_1")
                    .unwrap()
                    .entity,
            )
            .unwrap()
            .position;
        assert!(
            (crate1_live.x - crate1_init.x).abs() < 0.01,
            "untouched crate must not drift in PIE!"
        );

        // Fire ballistic round + Friedlander blast inside PIE, then Stop & verify bit-exact restore!
        if let Some(ref mut pie) = editor.pie_session {
            pie.fire_ballistic_round(&mut ctx);
            pie.trigger_friedlander_blast(&mut ctx);
        }
        for _ in 0..10 {
            editor.update(&mut ctx, 1.0 / 60.0);
        }
        let pre_pie_positions: Vec<Vec3> = editor
            .pie_session
            .as_ref()
            .unwrap()
            .saved_objects
            .iter()
            .map(|o| o.position)
            .collect();
        editor.execute_command(&mut ctx, CMD_TOGGLE_PIE, Vec3::ZERO);
        assert!(editor.pie_session.is_none());
        let post_pie_positions: Vec<Vec3> = editor.objects.iter().map(|o| o.position).collect();
        assert_eq!(pre_pie_positions, post_pie_positions);

        // 2. Multi-selection parenting (`Ctrl+P`) & terrain brush sculpting:
        editor.multi_selected = vec![5, 6];
        editor.selected_uid = Some(5);
        editor.execute_command(&mut ctx, CMD_PARENT_SELECTION, Vec3::ZERO);
        assert_eq!(
            editor
                .objects
                .iter()
                .find(|o| o.uid == 6)
                .unwrap()
                .parent_uid,
            Some(5)
        );

        editor
            .sculpt
            .apply_brush_stroke(&mut ctx, Vec2::ZERO, false, 0.25);
        assert!(editor.sculpt.dirty_strokes >= 1);

        // 3. `.mrks` export + import roundtrip:
        let tmp_mrks = std::env::temp_dir().join("monorok_creator_roundtrip_test.mrks");
        editor.set_save_path(&tmp_mrks);
        editor.execute_command(&mut ctx, CMD_SAVE_SCENE, Vec3::ZERO);
        let loaded_n = editor.load_scene_from_mrks(&mut ctx, &tmp_mrks).unwrap();
        assert_eq!(loaded_n, initial_count);
        let _ = std::fs::remove_file(&tmp_mrks);

        // 4. Engine headless smoke run:
        let summary = Engine::default().run_headless::<CreatorEditor>(5);
        assert_eq!(summary.fixed_ticks_run, 5);
    }

    #[test]
    fn pie_hero_walks_onto_and_jumps_onto_cylinder_bouncy_pad_without_getting_stuck_in_air() {
        let mut ctx = EngineContext::default();
        let mut editor = CreatorEditor::setup(&mut ctx);
        editor.execute_command(&mut ctx, CMD_TOGGLE_PIE, Vec3::ZERO);

        // Case A: Hero walks horizontally from ground (`x = -1.2, y = 0.68, z = 1.2`) into Bouncy_Launch_Pad (`-2.8, 0.18, 1.2`):
        {
            let pie = editor.pie_session.as_mut().unwrap();
            pie.hero_pos = Vec3::new(-1.35, 0.68, 1.2);
            pie.hero_vel = Vec3::new(-6.2, 0.0, 0.0);
            pie.hero_grounded = true;
        }
        let mut walk_peak_y = 0.0_f32;
        for _ in 0..45 {
            if let Some(ref mut pie) = editor.pie_session {
                if pie.hero_pos.x > -2.6 && pie.hero_pos.y < 1.2 {
                    pie.hero_vel.x = -6.2;
                }
                walk_peak_y = walk_peak_y.max(pie.hero_pos.y);
            }
            editor.update(&mut ctx, 1.0 / 60.0);
        }
        assert!(
            walk_peak_y > 3.5,
            "walking into jump pad must climb & launch hero above 3.5 m (got {walk_peak_y}, final={:?})",
            editor.pie_session.as_ref().unwrap().hero_pos
        );

        // Case B: Hero drops straight down onto top of Bouncy_Launch_Pad from `y = 2.5 m` -> must launch high AND fall back down!
        {
            let pie = editor.pie_session.as_mut().unwrap();
            pie.hero_pos = Vec3::new(-2.8, 2.5, 1.2);
            pie.hero_vel = Vec3::ZERO;
            pie.hero_grounded = false;
        }
        let mut drop_peak_y = 0.0_f32;
        let mut min_after_peak_y = f32::INFINITY;
        let mut reached_apex = false;
        for _ in 0..110 {
            editor.update(&mut ctx, 1.0 / 60.0);
            let y = editor.pie_session.as_ref().unwrap().hero_pos.y;
            if y > 4.2 {
                reached_apex = true;
            }
            drop_peak_y = drop_peak_y.max(y);
            if reached_apex {
                min_after_peak_y = min_after_peak_y.min(y);
            }
        }
        assert!(
            drop_peak_y > 4.5 && min_after_peak_y < 2.2,
            "jumping onto jump pad must launch > 4.5 m and fall back down without sticking (peak={drop_peak_y}, min_after={min_after_peak_y})"
        );

        // Case C: Diagonal approach at 240 FPS (`dt = 1/240 s`, sub-skin-width micro-steps!) from spawn-side quadrant:
        {
            let pie = editor.pie_session.as_mut().unwrap();
            pie.hero_pos = Vec3::new(-1.65, 0.68, 2.35);
            pie.hero_vel = Vec3::ZERO;
            pie.hero_grounded = true;
        }
        let mut diag_peak_y = 0.0_f32;
        for _ in 0..160 {
            if let Some(ref mut pie) = editor.pie_session {
                if pie.hero_pos.y < 1.2 {
                    let to_pad = (Vec3::new(-2.8, 0.68, 1.2) - pie.hero_pos).normalize_or_zero();
                    pie.hero_vel.x = to_pad.x * 6.2;
                    pie.hero_vel.z = to_pad.z * 6.2;
                }
                diag_peak_y = diag_peak_y.max(pie.hero_pos.y);
            }
            editor.update(&mut ctx, 1.0 / 240.0);
        }
        assert!(
            diag_peak_y > 3.5,
            "240 FPS diagonal walk into jump pad must launch hero > 3.5 m (got {diag_peak_y})"
        );
    }
}
