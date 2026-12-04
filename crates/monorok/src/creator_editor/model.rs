//! Data model, hierarchy parenting, Luau gameplay behaviors, PBR material presets, coalesced
//! 64-step Undo/Redo stack, and `.mrks` scene import/export for [`super::CreatorEditor`] (`TOOL-009`).

use std::fmt::Write as _;
use std::path::Path;

use monorok_core::{Color, Quat, Vec3};
use monorok_ecs::{Entity, PointLight, Transform};
use monorok_scene::{RuntimeMaterialDesc, RuntimeMeshAsset};

use crate::EngineContext;

/// Built-in procedural 3D mesh primitive kind selectable in the editor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MeshPrimitiveKind {
    Cube,
    Sphere,
    Cylinder,
}

impl MeshPrimitiveKind {
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Cube => "Cube",
            Self::Sphere => "Sphere",
            Self::Cylinder => "Cylinder",
        }
    }

    #[must_use]
    pub fn from_label(s: &str) -> Self {
        match s {
            "Sphere" => Self::Sphere,
            "Cylinder" => Self::Cylinder,
            _ => Self::Cube,
        }
    }
}

/// Live parameterized Luau gameplay behavior attached to an [`EditorObject`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LuauBehaviorKind {
    #[default]
    None = 0,
    HoverSine = 1,
    PatrolAxisX = 2,
    OrbitCircle = 3,
    SpinTurntable = 4,
}

impl LuauBehaviorKind {
    pub const ALL: [Self; 5] = [
        Self::None,
        Self::HoverSine,
        Self::PatrolAxisX,
        Self::OrbitCircle,
        Self::SpinTurntable,
    ];

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::None => "None",
            Self::HoverSine => "Hover",
            Self::PatrolAxisX => "PatrolX",
            Self::OrbitCircle => "Orbit",
            Self::SpinTurntable => "Spin",
        }
    }

    #[must_use]
    pub fn from_label(s: &str) -> Self {
        match s {
            "Hover" => Self::HoverSine,
            "PatrolX" => Self::PatrolAxisX,
            "Orbit" => Self::OrbitCircle,
            "Spin" => Self::SpinTurntable,
            _ => Self::None,
        }
    }

    /// Evaluates analytical position offset `(base_pos -> pos(t))` and yaw delta `(deg)` at `t_sec`
    /// for both `PIE` runtime execution and the live 60-step 3D Trajectory Preview Ribbon!
    #[must_use]
    pub fn evaluate_pose(
        self,
        base_pos: Vec3,
        base_rot_deg: Vec3,
        speed: f32,
        amp: f32,
        t_sec: f32,
    ) -> (Vec3, Vec3) {
        let w = speed.max(0.05) * 1.8;
        let a = amp.max(0.0);
        match self {
            Self::None => (base_pos, base_rot_deg),
            Self::HoverSine => (base_pos + Vec3::Y * ((t_sec * w).sin() * a), base_rot_deg),
            Self::PatrolAxisX => (
                base_pos + Vec3::X * ((t_sec * w * 0.65).sin() * a * 2.0),
                base_rot_deg,
            ),
            Self::OrbitCircle => {
                let ang = t_sec * w * 0.55;
                let offset = Vec3::new(ang.cos() * a * 1.6, 0.0, ang.sin() * a * 1.6)
                    - Vec3::new(a * 1.6, 0.0, 0.0);
                (
                    base_pos + offset,
                    base_rot_deg + Vec3::Y * (ang.to_degrees()),
                )
            }
            Self::SpinTurntable => (base_pos, base_rot_deg + Vec3::Y * (t_sec * speed * 90.0)),
        }
    }

    /// Generates the equivalent live Luau script snippet displayed in the Studio Luau Dock.
    #[must_use]
    pub fn luau_snippet(self, speed: f32, amp: f32) -> String {
        match self {
            Self::None => "-- Attach a live Luau behavior above to preview its 3D trajectory!".to_string(),
            Self::HoverSine => format!(
                "function on_tick(self, t)\n  self.pos.y = self.base_y + math.sin(t * {:.2}) * {:.2}\nend",
                speed * 1.8, amp
            ),
            Self::PatrolAxisX => format!(
                "function on_tick(self, t)\n  self.pos.x = self.base_x + math.sin(t * {:.2}) * {:.2}\nend",
                speed * 1.17, amp * 2.0
            ),
            Self::OrbitCircle => format!(
                "function on_tick(self, t)\n  local a = t * {:.2}\n  self.pos = self.origin + vec3(math.cos(a), 0, math.sin(a)) * {:.2}\nend",
                speed * 0.99, amp * 1.6
            ),
            Self::SpinTurntable => format!(
                "function on_tick(self, dt)\n  self.rot_y = self.rot_y + {:.1} * dt\nend",
                speed * 90.0
            ),
        }
    }
}

/// Interactive gameplay & physics behavior attached to an [`EditorObject`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GameplayRole {
    /// Immovable architectural collider (floors, walls, platforms, pillars).
    StaticCollider,
    /// 6-DOF simulated rigid body pushed on contact & affected by gravity/ballistics/blasts during `PIE`.
    DynamicRigidBody,
    /// High-impulse upward launch pad (`Space` / contact bounce during `PIE`).
    BouncyPad,
    /// Spinning collectible objective orb with 3D spatial chime during `PIE`.
    GoalOrb,
    /// Where the playable test character spawns when pressing `F5` (`PIE`).
    PlayerSpawn,
    /// Pure omnidirectional point light source (`ReSTIR DI` + volumetrics).
    PointLightNode,
}

impl GameplayRole {
    pub const ALL: [Self; 5] = [
        Self::StaticCollider,
        Self::DynamicRigidBody,
        Self::BouncyPad,
        Self::GoalOrb,
        Self::PlayerSpawn,
    ];

    #[must_use]
    pub const fn short_label(self) -> &'static str {
        match self {
            Self::StaticCollider => "Static",
            Self::DynamicRigidBody => "Dynamic",
            Self::BouncyPad => "Bouncer",
            Self::GoalOrb => "Goal",
            Self::PlayerSpawn => "Spawn",
            Self::PointLightNode => "Light",
        }
    }

    #[must_use]
    pub fn from_short_label(s: &str) -> Self {
        match s {
            "Dynamic" => Self::DynamicRigidBody,
            "Bouncer" => Self::BouncyPad,
            "Goal" => Self::GoalOrb,
            "Spawn" => Self::PlayerSpawn,
            "Light" => Self::PointLightNode,
            _ => Self::StaticCollider,
        }
    }

    #[must_use]
    pub const fn badge_color(self) -> Color {
        match self {
            Self::StaticCollider => Color::rgba8(136, 148, 172, 255),
            Self::DynamicRigidBody => Color::rgba8(232, 93, 42, 255),
            Self::BouncyPad => Color::rgba8(186, 104, 255, 255),
            Self::GoalOrb => Color::rgba8(214, 167, 79, 255),
            Self::PlayerSpawn => Color::rgba8(56, 189, 168, 255),
            Self::PointLightNode => Color::rgba8(255, 214, 102, 255),
        }
    }
}

/// Authoring-time record for an object inside [`super::CreatorEditor`], synchronized 1:1 to ECS.
#[derive(Clone, Debug, PartialEq)]
pub struct EditorObject {
    pub uid: u64,
    pub parent_uid: Option<u64>,
    pub entity: Entity,
    pub name: String,
    pub visible: bool,
    pub primitive: MeshPrimitiveKind,
    pub custom_mesh_id: Option<u32>,
    pub role: GameplayRole,
    pub position: Vec3,
    pub rotation_deg: Vec3,
    pub scale: Vec3,
    pub material_slot: u32,
    pub base_rgb: [f32; 3],
    pub metallic: f32,
    pub roughness: f32,
    pub clearcoat: f32,
    pub emissive_strength: f32,
    pub mass_kg: f32,
    pub bounciness: f32,
    pub spin_deg_s: f32,
    pub light_lumens: f32,
    pub light_range_m: f32,
    pub behavior: LuauBehaviorKind,
    pub behavior_speed: f32,
    pub behavior_amplitude: f32,
}

impl EditorObject {
    #[must_use]
    pub fn euler_quat(&self) -> Quat {
        let rx = self.rotation_deg.x.to_radians();
        let ry = self.rotation_deg.y.to_radians();
        let rz = self.rotation_deg.z.to_radians();
        Quat::from_rotation_y(ry)
            * Quat::from_axis_angle(Vec3::X, rx)
            * Quat::from_axis_angle(Vec3::Z, rz)
    }

    #[must_use]
    pub fn to_ecs_transform(&self) -> Transform {
        Transform {
            position: self.position,
            rotation: self.euler_quat(),
            scale: Vec3::new(
                self.scale.x.max(0.05),
                self.scale.y.max(0.05),
                self.scale.z.max(0.05),
            ),
        }
    }

    /// Synchronizes transform, visibility, PBR material, and optional point light to `ctx`.
    pub fn sync_to_engine(&self, ctx: &mut EngineContext) {
        let tick = ctx.world.tick;
        let tr = self.to_ecs_transform();
        if ctx.world.is_alive(self.entity) {
            ctx.world.transforms.insert_tracked(self.entity, tr, tick);
            ctx.world
                .previous_transforms
                .insert(self.entity, monorok_ecs::PreviousTransform(tr));
            if let Some(r) = ctx.world.renderables.get_mut_tracked(self.entity, tick) {
                r.visible = self.visible;
                if let Some(cm) = self.custom_mesh_id {
                    r.meshlet_asset_id = cm;
                }
            }
            if self.role == GameplayRole::PointLightNode || self.light_lumens > 1.0 {
                ctx.world.point_lights.insert_tracked(
                    self.entity,
                    PointLight {
                        color: Vec3::new(self.base_rgb[0], self.base_rgb[1], self.base_rgb[2]),
                        intensity_lumens: if self.visible { self.light_lumens } else { 0.0 },
                        range_m: self.light_range_m.max(0.5),
                        ..PointLight::default()
                    },
                    tick,
                );
            }
        }
        let em = self.emissive_strength.max(0.0);
        let existing_tex = ctx
            .assets
            .materials()
            .get(self.material_slot as usize)
            .and_then(|m| m.albedo_texture);
        let existing_norm = ctx
            .assets
            .materials()
            .get(self.material_slot as usize)
            .and_then(|m| m.normal_texture);
        let existing_mr = ctx
            .assets
            .materials()
            .get(self.material_slot as usize)
            .and_then(|m| m.metallic_roughness_texture);
        let existing_uv = ctx
            .assets
            .materials()
            .get(self.material_slot as usize)
            .map_or(1.0, |m| m.uv_scale);
        let _ = ctx.assets.update_material(
            self.material_slot,
            RuntimeMaterialDesc {
                base_color: [self.base_rgb[0], self.base_rgb[1], self.base_rgb[2], 1.0],
                emissive: [
                    self.base_rgb[0] * em,
                    self.base_rgb[1] * em,
                    self.base_rgb[2] * em,
                ],
                metallic: self.metallic.clamp(0.0, 1.0),
                roughness: self.roughness.clamp(0.03, 1.0),
                clearcoat: self.clearcoat.clamp(0.0, 1.0),
                clearcoat_roughness: 0.06,
                albedo_texture: existing_tex,
                normal_texture: existing_norm,
                metallic_roughness_texture: existing_mr,
                uv_scale: existing_uv,
                ..RuntimeMaterialDesc::default()
            },
        );
    }
}

/// Checks if setting `child_uid.parent_uid = Some(candidate_parent)` would create a cycle.
#[must_use]
pub fn would_create_parent_cycle(
    objects: &[EditorObject],
    child_uid: u64,
    candidate_parent: u64,
) -> bool {
    if child_uid == candidate_parent {
        return true;
    }
    let mut cur = Some(candidate_parent);
    let mut guard = 0usize;
    while let Some(id) = cur {
        if id == child_uid || guard > objects.len() {
            return true;
        }
        cur = objects
            .iter()
            .find(|o| o.uid == id)
            .and_then(|o| o.parent_uid);
        guard += 1;
    }
    false
}

/// Collects `root_uids` plus all transitive descendants (`parent_uid` chain) in `objects`.
#[must_use]
pub fn expand_with_descendants(objects: &[EditorObject], root_uids: &[u64]) -> Vec<u64> {
    let mut set: Vec<u64> = root_uids.to_vec();
    loop {
        let mut added = false;
        for o in objects {
            if let Some(pid) = o.parent_uid {
                if set.contains(&pid) && !set.contains(&o.uid) {
                    set.push(o.uid);
                    added = true;
                }
            }
        }
        if !added {
            break;
        }
    }
    set
}

/// Curated 1-click PBR material preset in the Inspector.
#[derive(Clone, Copy, Debug)]
pub struct MaterialPreset {
    pub name: &'static str,
    pub rgb: [f32; 3],
    pub metallic: f32,
    pub roughness: f32,
    pub clearcoat: f32,
    pub emissive: f32,
}

pub const MATERIAL_PRESETS: [MaterialPreset; 6] = [
    MaterialPreset {
        name: "Wet Slate",
        rgb: [0.22, 0.25, 0.31],
        metallic: 0.08,
        roughness: 0.16,
        clearcoat: 0.80,
        emissive: 0.0,
    },
    MaterialPreset {
        name: "Gold",
        rgb: [0.94, 0.72, 0.28],
        metallic: 0.96,
        roughness: 0.14,
        clearcoat: 0.20,
        emissive: 0.0,
    },
    MaterialPreset {
        name: "Ember",
        rgb: [0.92, 0.36, 0.16],
        metallic: 0.15,
        roughness: 0.34,
        clearcoat: 0.25,
        emissive: 0.35,
    },
    MaterialPreset {
        name: "Steel",
        rgb: [0.76, 0.79, 0.84],
        metallic: 0.92,
        roughness: 0.22,
        clearcoat: 0.10,
        emissive: 0.0,
    },
    MaterialPreset {
        name: "Timber",
        rgb: [0.68, 0.49, 0.31],
        metallic: 0.04,
        roughness: 0.68,
        clearcoat: 0.05,
        emissive: 0.0,
    },
    MaterialPreset {
        name: "Neon Jade",
        rgb: [0.22, 0.88, 0.72],
        metallic: 0.20,
        roughness: 0.18,
        clearcoat: 0.60,
        emissive: 2.2,
    },
];

/// Registered reusable mesh asset handles inside [`super::CreatorEditor`].
#[derive(Clone, Copy, Debug, Default)]
pub struct EditorMeshBank {
    pub cube: u32,
    pub sphere: u32,
    pub cylinder: u32,
}

impl EditorMeshBank {
    pub fn register_all(ctx: &mut EngineContext) -> Self {
        Self {
            cube: ctx.assets.register_mesh(RuntimeMeshAsset::unit_cube()),
            sphere: ctx
                .assets
                .register_mesh(RuntimeMeshAsset::uv_sphere(0.5, 22, 28)),
            cylinder: ctx
                .assets
                .register_mesh(RuntimeMeshAsset::cylinder(0.5, 1.0, 24)),
        }
    }

    #[must_use]
    pub const fn mesh_for(self, kind: MeshPrimitiveKind) -> u32 {
        match kind {
            MeshPrimitiveKind::Cube => self.cube,
            MeshPrimitiveKind::Sphere => self.sphere,
            MeshPrimitiveKind::Cylinder => self.cylinder,
        }
    }
}

/// Reversible document snapshot entry on the 64-step Undo/Redo stack (`Ctrl+Z` / `Ctrl+Y`).
#[derive(Clone, Debug)]
pub struct UndoSnapshot {
    pub description: String,
    pub objects: Vec<EditorObject>,
    pub selected_uid: Option<u64>,
}

/// 64-step coalesced Undo/Redo history (`Raskin`: universal undo replaces nag dialogs!).
#[derive(Clone, Debug, Default)]
pub struct EditorUndoStack {
    undo_stack: Vec<UndoSnapshot>,
    redo_stack: Vec<UndoSnapshot>,
    pending_drag_before: Option<UndoSnapshot>,
}

impl EditorUndoStack {
    pub fn record_discrete(
        &mut self,
        desc: impl Into<String>,
        before_objects: &[EditorObject],
        before_sel: Option<u64>,
    ) {
        if self.undo_stack.len() >= 64 {
            self.undo_stack.remove(0);
        }
        self.undo_stack.push(UndoSnapshot {
            description: desc.into(),
            objects: before_objects.to_vec(),
            selected_uid: before_sel,
        });
        self.redo_stack.clear();
    }

    pub fn begin_coalesced_drag(
        &mut self,
        desc: impl Into<String>,
        objects: &[EditorObject],
        sel: Option<u64>,
    ) {
        if self.pending_drag_before.is_none() {
            self.pending_drag_before = Some(UndoSnapshot {
                description: desc.into(),
                objects: objects.to_vec(),
                selected_uid: sel,
            });
        }
    }

    pub fn commit_coalesced_drag(&mut self, current_objects: &[EditorObject]) {
        if let Some(snap) = self.pending_drag_before.take() {
            if snap.objects != current_objects {
                if self.undo_stack.len() >= 64 {
                    self.undo_stack.remove(0);
                }
                self.undo_stack.push(snap);
                self.redo_stack.clear();
            }
        }
    }

    pub fn undo(
        &mut self,
        current_objects: &[EditorObject],
        current_sel: Option<u64>,
    ) -> Option<UndoSnapshot> {
        let prev = self.undo_stack.pop()?;
        self.redo_stack.push(UndoSnapshot {
            description: prev.description.clone(),
            objects: current_objects.to_vec(),
            selected_uid: current_sel,
        });
        Some(prev)
    }

    pub fn redo(
        &mut self,
        current_objects: &[EditorObject],
        current_sel: Option<u64>,
    ) -> Option<UndoSnapshot> {
        let next = self.redo_stack.pop()?;
        self.undo_stack.push(UndoSnapshot {
            description: next.description.clone(),
            objects: current_objects.to_vec(),
            selected_uid: current_sel,
        });
        Some(next)
    }

    #[must_use]
    pub fn counts(&self) -> (usize, usize) {
        (self.undo_stack.len(), self.redo_stack.len())
    }
}

/// Parsed `.mrks` node descriptor returned by [`import_editor_scene_mrks`].
#[derive(Clone, Debug)]
pub struct ImportedEditorNode {
    pub uid: u64,
    pub parent_uid: Option<u64>,
    pub name: String,
    pub role: GameplayRole,
    pub primitive: MeshPrimitiveKind,
    pub position: Vec3,
    pub rotation_deg: Vec3,
    pub scale: Vec3,
    pub base_rgb: [f32; 3],
    pub metallic: f32,
    pub roughness: f32,
    pub clearcoat: f32,
    pub emissive_strength: f32,
    pub behavior: LuauBehaviorKind,
    pub behavior_speed: f32,
    pub behavior_amplitude: f32,
}

/// Serializes all [`EditorObject`]s (including hierarchy `parent` & Luau `beh`) into `.mrks` (`SER-001`).
///
/// # Errors
/// Returns a descriptive `String` if parent directories or `path` cannot be written to disk.
pub fn export_editor_scene_mrks(objects: &[EditorObject], path: &Path) -> Result<usize, String> {
    let mut out = String::with_capacity(objects.len() * 220 + 128);
    let _ = writeln!(out, "# Monorok Creator Scene (.mrks v2)");
    for obj in objects {
        let parent_id = obj.parent_uid.unwrap_or(0);
        let _ = writeln!(
            out,
            "node \"{}\" uid={} parent={} role=\"{}\" prim=\"{}\" pos=({:.3},{:.3},{:.3}) euler=({:.2},{:.2},{:.2}) scale=({:.3},{:.3},{:.3}) rgb=({:.3},{:.3},{:.3}) pbr=({:.2},{:.2},{:.2},{:.2}) beh=\"{}\" bparam=({:.2},{:.2})",
            obj.name.replace('"', "'"),
            obj.uid,
            parent_id,
            obj.role.short_label(),
            obj.primitive.label(),
            obj.position.x,
            obj.position.y,
            obj.position.z,
            obj.rotation_deg.x,
            obj.rotation_deg.y,
            obj.rotation_deg.z,
            obj.scale.x,
            obj.scale.y,
            obj.scale.z,
            obj.base_rgb[0],
            obj.base_rgb[1],
            obj.base_rgb[2],
            obj.metallic,
            obj.roughness,
            obj.clearcoat,
            obj.emissive_strength,
            obj.behavior.label(),
            obj.behavior_speed,
            obj.behavior_amplitude
        );
    }
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
    }
    let bytes = out.len();
    std::fs::write(path, out).map_err(|e| e.to_string())?;
    Ok(bytes)
}

fn extract_quoted<'a>(line: &'a str, key: &str) -> Option<&'a str> {
    let idx = line.find(key)?;
    let rest = &line[idx + key.len()..];
    let end = rest.find('"')?;
    Some(&rest[..end])
}

fn extract_tuple(line: &str, key: &str) -> Option<Vec<f32>> {
    let idx = line.find(key)?;
    let rest = &line[idx + key.len()..];
    let end = rest.find(')')?;
    let vals: Vec<f32> = rest[..end]
        .split(',')
        .filter_map(|t| t.trim().parse::<f32>().ok())
        .collect();
    Some(vals)
}

fn extract_u64_kv(line: &str, key: &str) -> Option<u64> {
    let idx = line.find(key)?;
    let rest = &line[idx + key.len()..];
    let token: String = rest.chars().take_while(char::is_ascii_digit).collect();
    token.parse::<u64>().ok()
}

/// Parses a `.mrks` Creator Studio scene file back into [`ImportedEditorNode`]s (`SER-001`).
///
/// # Errors
/// Returns a descriptive `String` if `path` cannot be read or contains zero valid scene nodes.
pub fn import_editor_scene_mrks(path: &Path) -> Result<Vec<ImportedEditorNode>, String> {
    let text = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
    let mut nodes = Vec::new();
    let mut auto_uid = 1u64;
    for raw in text.lines() {
        let line = raw.trim();
        if !line.starts_with("node \"") {
            continue;
        }
        let Some(name) = extract_quoted(line, "node \"") else {
            continue;
        };
        let uid = extract_u64_kv(line, "uid=").unwrap_or(auto_uid);
        auto_uid = auto_uid.max(uid + 1);
        let parent_raw = extract_u64_kv(line, "parent=").unwrap_or(0);
        let role = extract_quoted(line, "role=\"")
            .map_or(GameplayRole::StaticCollider, GameplayRole::from_short_label);
        let prim = extract_quoted(line, "prim=\"")
            .map_or(MeshPrimitiveKind::Cube, MeshPrimitiveKind::from_label);
        let pos_v = extract_tuple(line, "pos=(").unwrap_or_default();
        let eul_v = extract_tuple(line, "euler=(").unwrap_or_default();
        let scl_v = extract_tuple(line, "scale=(").unwrap_or_default();
        let rgb_v = extract_tuple(line, "rgb=(").unwrap_or_default();
        let pbr_v = extract_tuple(line, "pbr=(").unwrap_or_default();
        let beh = extract_quoted(line, "beh=\"")
            .map_or(LuauBehaviorKind::None, LuauBehaviorKind::from_label);
        let bp_v = extract_tuple(line, "bparam=(").unwrap_or_default();

        nodes.push(ImportedEditorNode {
            uid,
            parent_uid: (parent_raw != 0).then_some(parent_raw),
            name: name.to_string(),
            role,
            primitive: prim,
            position: Vec3::new(
                pos_v.first().copied().unwrap_or(0.0),
                pos_v.get(1).copied().unwrap_or(0.0),
                pos_v.get(2).copied().unwrap_or(0.0),
            ),
            rotation_deg: Vec3::new(
                eul_v.first().copied().unwrap_or(0.0),
                eul_v.get(1).copied().unwrap_or(0.0),
                eul_v.get(2).copied().unwrap_or(0.0),
            ),
            scale: Vec3::new(
                scl_v.first().copied().unwrap_or(1.0),
                scl_v.get(1).copied().unwrap_or(1.0),
                scl_v.get(2).copied().unwrap_or(1.0),
            ),
            base_rgb: [
                rgb_v.first().copied().unwrap_or(0.7),
                rgb_v.get(1).copied().unwrap_or(0.7),
                rgb_v.get(2).copied().unwrap_or(0.7),
            ],
            metallic: pbr_v.first().copied().unwrap_or(0.1),
            roughness: pbr_v.get(1).copied().unwrap_or(0.4),
            clearcoat: pbr_v.get(2).copied().unwrap_or(0.05),
            emissive_strength: pbr_v.get(3).copied().unwrap_or(0.0),
            behavior: beh,
            behavior_speed: bp_v.first().copied().unwrap_or(1.0),
            behavior_amplitude: bp_v.get(1).copied().unwrap_or(1.2),
        });
    }
    if nodes.is_empty() {
        return Err(format!(
            "no valid 'node' entries found in {}",
            path.display()
        ));
    }
    Ok(nodes)
}
