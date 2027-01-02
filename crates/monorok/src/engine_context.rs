use monorok_core::{GpuFrameTimings, Quat, Vec3};
use monorok_ecs::{Entity, PointLight, Renderable, SpotLight, Transform, World};
use monorok_input::{
    ActionId, ActionKind, ActionMap, DeterministicInputFrame, InputSource, KeyCode, RawInputState,
};
use monorok_platform::FileChangeEvent;
#[cfg(feature = "assets")]
use monorok_scene::RuntimeMeshAsset;
use monorok_scene::{
    EngineAssetStore, MeshLodStep, RuntimeFoliageLayerDesc, RuntimeMaterialDesc,
    RuntimeTerrainDesc, RuntimeVfxEmitterDesc, SceneEnvironment, SurfaceInteractionStamp,
};

#[cfg(feature = "audio")]
use crate::audio_bridge;
#[cfg(feature = "dev-overlay")]
use crate::LiveInspectorOverlay;
use crate::WindowHostControl;

/// Borrow-free gameplay context passed to [`crate::Game`] callbacks (`API-002`, `API-003`).
///
/// Built directly atop [`monorok_ecs::World`], [`monorok_input::ActionMap`], [`EngineAssetStore`],
/// and optional [`monorok_ui::UiTree`] / [`monorok_ui::SpriteBatcher`], all of which remain
/// directly accessible when dropping down a layer.
#[derive(Debug)]
pub struct EngineContext {
    pub world: World,
    pub job_pool: monorok_core::JobPool,
    pub actions: ActionMap,
    pub environment: SceneEnvironment,
    pub assets: EngineAssetStore,
    #[cfg(feature = "ui")]
    pub ui_tree: monorok_ui::UiTree,
    #[cfg(feature = "ui")]
    pub sprite_batcher: monorok_ui::SpriteBatcher,
    #[cfg(feature = "ui")]
    pub canvas_2d: monorok_ui::Canvas2D,
    #[cfg(feature = "audio")]
    pub audio: audio_bridge::AudioHostQueue,
    pub window_control: WindowHostControl,
    #[cfg(feature = "dev-overlay")]
    pub live_overlay: LiveInspectorOverlay,
    pub(crate) gpu_timings: GpuFrameTimings,
    pub(crate) hot_reload_events: Vec<FileChangeEvent>,
    pub(crate) current_input: DeterministicInputFrame,
    pub(crate) raw_input: RawInputState,
    pub(crate) window_extent: (u32, u32),
    #[cfg(feature = "physics")]
    pub(crate) auto_step_physics: bool,
}

impl Default for EngineContext {
    fn default() -> Self {
        let workers = std::thread::available_parallelism().map_or(2, |n| n.get().clamp(2, 8));
        let mut actions = ActionMap::new();
        // Default WASD + Space bindings so minimal games work out of the box (`API-004`).
        actions.register_action(ActionId(1), "MoveHorizontal", ActionKind::Axis, 0.12);
        actions.bind(ActionId(1), InputSource::Key(KeyCode::KeyD), 1.0);
        actions.bind(ActionId(1), InputSource::Key(KeyCode::KeyA), -1.0);
        actions.register_action(ActionId(2), "MoveVertical", ActionKind::Axis, 0.12);
        actions.bind(ActionId(2), InputSource::Key(KeyCode::KeyW), 1.0);
        actions.bind(ActionId(2), InputSource::Key(KeyCode::KeyS), -1.0);
        actions.register_action(ActionId(3), "Jump", ActionKind::Digital, 0.10);
        actions.bind(ActionId(3), InputSource::Key(KeyCode::Space), 1.0);

        let raw = RawInputState::new();
        let current_input = actions.sample_frame(&raw, 0);
        Self {
            world: World::new(),
            job_pool: monorok_core::JobPool::new(workers),
            actions,
            environment: SceneEnvironment::default(),
            assets: EngineAssetStore::default(),
            #[cfg(feature = "ui")]
            ui_tree: monorok_ui::UiTree::new(1.0),
            #[cfg(feature = "ui")]
            sprite_batcher: monorok_ui::SpriteBatcher::default(),
            #[cfg(feature = "ui")]
            canvas_2d: monorok_ui::Canvas2D::new(),
            #[cfg(feature = "audio")]
            audio: audio_bridge::AudioHostQueue::default(),
            window_control: WindowHostControl::default(),
            #[cfg(feature = "dev-overlay")]
            live_overlay: LiveInspectorOverlay::default(),
            gpu_timings: GpuFrameTimings::default(),
            hot_reload_events: Vec::new(),
            current_input,
            raw_input: raw,
            window_extent: (1280, 720),
            #[cfg(feature = "physics")]
            auto_step_physics: false,
        }
    }
}

/// Summary returned by [`EngineContext::spawn_glb_bundle`] (`ENT-010`).
#[cfg(feature = "assets")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpawnedGlbBundle {
    pub entity: Entity,
    pub scene_node_id: Option<u32>,
    pub meshlet_count: usize,
    pub triangle_count: usize,
}

/// Summary returned by [`EngineContext::spawn_glb_scene_hierarchy`] (`ENT-010`, `AST-001`, `ANIM-001`).
#[cfg(feature = "assets")]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpawnedGlbSceneHierarchy {
    pub entities: Vec<Entity>,
    pub scene_node_ids: Vec<u32>,
    pub material_count: usize,
    pub skeleton_joint_count: usize,
    pub animation_clip_count: usize,
}

#[cfg(all(feature = "assets", feature = "animation"))]
fn topologically_order_glb_skin_joints(
    glb_scene: &crate::assets::ExtractedGlbScene,
    skin: &crate::assets::GlbSkin,
) -> Vec<(usize, usize, Option<usize>)> {
    let mut parent_of_node = std::collections::BTreeMap::new();
    for (p_idx, n) in glb_scene.nodes.iter().enumerate() {
        for &c_idx in &n.children {
            parent_of_node.insert(c_idx, p_idx);
        }
    }

    let mut node_to_orig_ord = std::collections::BTreeMap::new();
    for (j_ord, &node_idx) in skin.joints.iter().enumerate() {
        node_to_orig_ord.entry(node_idx).or_insert(j_ord);
    }

    let find_parent_joint = |start: usize| -> Option<usize> {
        let mut cur = parent_of_node.get(&start).copied();
        let mut steps = 0usize;
        while let Some(p) = cur {
            if node_to_orig_ord.contains_key(&p) {
                return Some(p);
            }
            steps += 1;
            if steps > glb_scene.nodes.len() {
                break;
            }
            cur = parent_of_node.get(&p).copied();
        }
        None
    };

    // Emit ancestors before descendants while preserving relative input order for roots/siblings.
    let mut topo_order: Vec<(usize, usize, Option<usize>)> = Vec::with_capacity(skin.joints.len());
    let mut emitted = std::collections::BTreeSet::new();
    let mut visiting = std::collections::BTreeSet::new();
    for (j_ord, &node_idx) in skin.joints.iter().enumerate() {
        if emitted.contains(&node_idx) {
            continue;
        }
        let mut chain = Vec::new();
        let mut cur = Some((node_idx, j_ord));
        visiting.clear();
        while let Some((n, ord)) = cur {
            if emitted.contains(&n) || !visiting.insert(n) {
                break;
            }
            let p_joint = find_parent_joint(n);
            chain.push((n, ord, p_joint));
            cur = p_joint.and_then(|pj| node_to_orig_ord.get(&pj).map(|&pord| (pj, pord)));
        }
        for (n, ord, p_joint) in chain.into_iter().rev() {
            if emitted.insert(n) {
                topo_order.push((n, ord, p_joint));
            }
        }
    }
    topo_order
}

/// Internal converter returning `(skeleton, clips, orig_joint_ordinal_to_bone_id)` with
/// `skin.joints` topologically ordered so parents always precede children (`AST-001`, `ANIM-001`).
#[cfg(all(feature = "assets", feature = "animation"))]
pub(crate) fn convert_glb_skin_and_animations_with_remap(
    glb_scene: &crate::assets::ExtractedGlbScene,
) -> Option<(
    monorok_anim::Skeleton,
    Vec<monorok_anim::AnimationClip>,
    Vec<u16>,
)> {
    let skin = glb_scene.skins.first()?;
    let topo_order = topologically_order_glb_skin_joints(glb_scene, skin);

    let mut skel = monorok_anim::Skeleton::new();
    let mut node_to_bone = std::collections::BTreeMap::new();
    let mut orig_ord_to_bone = vec![0u16; skin.joints.len()];
    for (node_idx, orig_ord, p_joint) in topo_order {
        let node = glb_scene.nodes.get(node_idx)?;
        let parent_bone = p_joint.and_then(|pj| node_to_bone.get(&pj).copied());
        let rest_local = Transform {
            position: node.translation,
            rotation: node.rotation,
            scale: node.scale,
        };
        let ibm = skin
            .inverse_bind_matrices
            .get(orig_ord)
            .copied()
            .unwrap_or(monorok_core::Mat4::IDENTITY);
        let bone_id = skel
            .add_joint(node.name.clone(), parent_bone, rest_local, ibm)
            .ok()?;
        node_to_bone.insert(node_idx, bone_id);
        if let Some(slot) = orig_ord_to_bone.get_mut(orig_ord) {
            *slot = bone_id.0;
        }
    }
    // Remap any duplicate node entries in `skin.joints` to their assigned `BoneId`.
    for (j_ord, &node_idx) in skin.joints.iter().enumerate() {
        if let Some(&bone_id) = node_to_bone.get(&node_idx) {
            orig_ord_to_bone[j_ord] = bone_id.0;
        }
    }

    let mut clips = Vec::with_capacity(glb_scene.animations.len());
    for anim in &glb_scene.animations {
        let mut clip = monorok_anim::AnimationClip::new(anim.name.clone(), anim.duration_sec);
        let mut by_bone: std::collections::BTreeMap<monorok_anim::BoneId, monorok_anim::BoneTrack> =
            std::collections::BTreeMap::new();
        let mut by_bone_scale: std::collections::BTreeMap<
            monorok_anim::BoneId,
            Vec<monorok_anim::Keyframe<Vec3>>,
        > = std::collections::BTreeMap::new();
        for ch in &anim.channels {
            let Some(&bone) = node_to_bone.get(&ch.target_node) else {
                continue;
            };
            match ch.path {
                crate::assets::GlbAnimPath::Translation => {
                    let track = by_bone
                        .entry(bone)
                        .or_insert_with(|| monorok_anim::BoneTrack {
                            bone,
                            translations: Vec::new(),
                            rotations: Vec::new(),
                        });
                    for (&t, &v) in ch.timestamps.iter().zip(&ch.translations) {
                        track.translations.push(monorok_anim::Keyframe {
                            time_sec: t,
                            value: v,
                        });
                    }
                }
                crate::assets::GlbAnimPath::Rotation => {
                    let track = by_bone
                        .entry(bone)
                        .or_insert_with(|| monorok_anim::BoneTrack {
                            bone,
                            translations: Vec::new(),
                            rotations: Vec::new(),
                        });
                    for (&t, &q) in ch.timestamps.iter().zip(&ch.rotations) {
                        track.rotations.push(monorok_anim::Keyframe {
                            time_sec: t,
                            value: q,
                        });
                    }
                }
                crate::assets::GlbAnimPath::Scale => {
                    let scale_keys = by_bone_scale.entry(bone).or_default();
                    for (&t, &s) in ch.timestamps.iter().zip(&ch.scales) {
                        scale_keys.push(monorok_anim::Keyframe {
                            time_sec: t,
                            value: s,
                        });
                    }
                }
            }
        }
        clip.tracks.extend(by_bone.into_values());
        for (bone, scales) in by_bone_scale {
            clip.add_scale_track(bone, scales);
        }
        clips.push(clip);
    }
    Some((skel, clips, orig_ord_to_bone))
}

/// Converts a glTF 2.0 `.glb` skin + keyframe animations into [`monorok_anim::Skeleton`] and
/// [`monorok_anim::AnimationClip`]s (`AST-001`, `ANIM-001`).
#[cfg(all(feature = "assets", feature = "animation"))]
#[must_use]
pub fn convert_glb_skin_and_animations(
    glb_scene: &crate::assets::ExtractedGlbScene,
) -> Option<(monorok_anim::Skeleton, Vec<monorok_anim::AnimationClip>)> {
    convert_glb_skin_and_animations_with_remap(glb_scene).map(|(skel, clips, _)| (skel, clips))
}

fn orient_forward_neg_z(direction: Vec3) -> Quat {
    let d = direction.normalize_or_zero();
    if d == Vec3::ZERO {
        return Quat::IDENTITY;
    }
    let fwd = Vec3::NEG_Z;
    let cos_a = fwd.dot(d).clamp(-1.0, 1.0);
    let axis = fwd.cross(d);
    if axis.length_sq() < 1e-8 {
        if cos_a > 0.0 {
            Quat::IDENTITY
        } else {
            Quat::from_rotation_y(std::f32::consts::PI)
        }
    } else {
        Quat::from_axis_angle(axis, cos_a.acos())
    }
}

impl EngineContext {
    /// Spawns a visible, shadow-casting mesh entity at `position` (`API-004`).
    ///
    /// Lower-level escape hatch: calls `world.spawn()`, `world.transforms.insert_tracked()`,
    /// and `world.renderables.insert_tracked()` (`API-002`).
    pub fn spawn_lit_mesh(&mut self, position: Vec3, meshlet_asset_id: u32) -> Entity {
        let entity = self.world.spawn();
        let tick = self.world.tick;
        self.world
            .transforms
            .insert_tracked(entity, Transform::from_position(position), tick);
        self.world.renderables.insert_tracked(
            entity,
            Renderable {
                meshlet_asset_id,
                material_slot: 0,
                cast_shadows: true,
                visible: true,
                culled: false,
            },
            tick,
        );
        entity
    }

    /// Spawns a scaled mesh entity bound to `material_slot`.
    pub fn spawn_mesh_with_material(
        &mut self,
        position: Vec3,
        scale: Vec3,
        mesh_id: u32,
        material_slot: u32,
    ) -> Entity {
        let e = self.spawn_lit_mesh(position, mesh_id);
        if let Some(tr) = self.world.transforms.get_mut(e) {
            tr.scale = scale;
        }
        if let Some(r) = self.world.renderables.get_mut(e) {
            r.material_slot = material_slot;
        }
        e
    }

    /// Registers a PBR material from `(color, metallic, roughness)` and spawns a scaled mesh entity.
    pub fn spawn_pbr_prop(
        &mut self,
        position: Vec3,
        scale: Vec3,
        mesh_id: u32,
        color: monorok_core::Color,
        metallic: f32,
        roughness: f32,
    ) -> Entity {
        let mat_slot = self.assets.register_material(RuntimeMaterialDesc {
            base_color: color.to_array(),
            metallic: metallic.clamp(0.0, 1.0),
            roughness: roughness.clamp(0.03, 1.0),
            ..RuntimeMaterialDesc::default()
        });
        self.spawn_mesh_with_material(position, scale, mesh_id, mat_slot)
    }

    /// Uploads a [`crate::assets::ProceduralImage`] into the runtime texture atlas and returns its ID.
    #[cfg(feature = "codecs")]
    pub fn register_image(&mut self, img: &monorok_codecs::ProceduralImage) -> u32 {
        self.assets
            .register_rgba8_texture(img.width, img.height, img.rgba8.clone())
    }

    /// Current mouse cursor position as a [`monorok_core::Vec2`] in window pixels.
    #[must_use]
    pub fn mouse_pos(&self) -> monorok_core::Vec2 {
        let (mx, my) = self.cursor_position_px();
        monorok_core::Vec2::new(mx, my)
    }

    /// Captures a borrow-free [`monorok_ui::UiInputFrame`] for [`monorok_ui::ImmediateUi::begin_frame`],
    /// leaving `self.world`, `self.assets`, `self.environment`, and `self.physics_mut()` freely mutable
    /// inside immediate-mode UI code (`UI-002`).
    #[cfg(feature = "ui")]
    #[must_use]
    pub fn ui_input(&self, dt_sec: f32) -> monorok_ui::UiInputFrame {
        monorok_ui::UiInputFrame::from_raw_input(&self.raw_input, self.window_extent, dt_sec)
    }

    /// Current client viewport size as a [`monorok_core::Vec2`] in pixels.
    #[must_use]
    pub fn viewport_size_vec2(&self) -> monorok_core::Vec2 {
        monorok_core::Vec2::new(self.window_extent.0 as f32, self.window_extent.1 as f32)
    }

    /// Builds a 3D [`monorok_core::ViewportRay`] from `screen_px` using the active camera.
    #[must_use]
    pub fn screen_ray(&self, screen_px: monorok_core::Vec2) -> monorok_core::ViewportRay {
        monorok_core::ViewportRay::from_screen_px(
            screen_px,
            self.viewport_size_vec2(),
            self.environment.camera_eye,
            self.environment.camera_target,
            self.environment.fov_y_degrees,
        )
    }

    /// Applies `(camera_eye, camera_target)` from a reusable [`monorok_core::CameraRig3D`].
    pub fn apply_camera_rig(&mut self, rig: &monorok_core::CameraRig3D) {
        let (eye, target) = rig.eye_and_target();
        self.environment.camera_eye = eye;
        self.environment.camera_target = target;
    }

    /// Read-only access to the `World`-hosted [`monorok_physics::PhysicsWorld`], if initialized.
    #[cfg(feature = "physics")]
    #[must_use]
    pub fn physics(&self) -> Option<&monorok_physics::PhysicsWorld> {
        self.world.resource::<monorok_physics::PhysicsWorld>()
    }

    /// Mutable access to the `World`-hosted [`monorok_physics::PhysicsWorld`] (lazily initialized on first
    /// call and automatically stepped + synced to ECS `Transform`s every `fixed_update` with zero cloning).
    #[cfg(feature = "physics")]
    #[allow(clippy::missing_panics_doc)]
    pub fn physics_mut(&mut self) -> &mut monorok_physics::PhysicsWorld {
        self.auto_step_physics = true;
        self.world.init_resource::<monorok_physics::PhysicsWorld>();
        self.world
            .resource_mut::<monorok_physics::PhysicsWorld>()
            .expect("PhysicsWorld resource initialized")
    }

    /// Binds `entity` to `handle` via [`monorok_physics::PhysicsBodyLink`] so `fixed_update`
    /// automatically synchronizes its 6-DOF `Transform` and `PreviousTransform`.
    #[cfg(feature = "physics")]
    pub fn bind_physics_body(&mut self, entity: Entity, handle: monorok_physics::BodyHandle) {
        self.auto_step_physics = true;
        self.world
            .insert_custom(entity, monorok_physics::PhysicsBodyLink(handle));
    }

    /// Spawns a PBR-shaded 3D mesh entity + coupled `PhysicsWorld` rigid body in one call, automatically
    /// syncing its `Transform` and triggering modal collision audio on impacts.
    #[cfg(feature = "physics")]
    #[allow(clippy::too_many_arguments)]
    pub fn spawn_pbr_rigid_body(
        &mut self,
        desc: monorok_physics::RigidBodyDesc,
        shape: monorok_physics::ColliderShape,
        scale: Vec3,
        mesh_id: u32,
        color: monorok_core::Color,
        metallic: f32,
        roughness: f32,
    ) -> (Entity, monorok_physics::BodyHandle) {
        let entity = self.spawn_pbr_prop(desc.position, scale, mesh_id, color, metallic, roughness);
        let handle = self.physics_mut().add_shaped_body(desc, shape);
        self.bind_physics_body(entity, handle);
        (entity, handle)
    }

    /// Projects a 3D world-space point onto 2D viewport pixel coordinates (`None` if behind camera).
    #[must_use]
    pub fn world_to_screen(&self, world_pos: Vec3) -> Option<monorok_core::Vec2> {
        monorok_core::world_to_screen_px(
            world_pos,
            self.viewport_size_vec2(),
            self.environment.camera_eye,
            self.environment.camera_target,
            self.environment.fov_y_degrees,
        )
    }

    /// Returns filesystem change events (`.luau`, `.slang`, `.mrks`, `.glb`, `.png`, `.wav`)
    /// detected during the current windowed frame (`BUD-006`, `BUD-007`).
    #[must_use]
    pub fn hot_reload_events(&self) -> &[FileChangeEvent] {
        &self.hot_reload_events
    }

    /// Registers an additional directory to be watched automatically by `Engine::run_windowed`.
    pub fn watch_hot_reload_dir(&mut self, dir: impl Into<std::path::PathBuf>) {
        self.window_control.watch_hot_reload_dir(dir);
    }

    /// Configures a direct GPU heightfield terrain (`0` ECS entities) and returns its mesh ID.
    pub fn set_terrain(&mut self, terrain: RuntimeTerrainDesc) -> u32 {
        self.assets.set_terrain(terrain)
    }

    /// Bilinearly samples active terrain elevation at `(world_x, world_z)`, if configured.
    #[must_use]
    pub fn sample_terrain_height(&self, world_x: f32, world_z: f32) -> Option<f32> {
        self.assets.sample_terrain_height(world_x, world_z)
    }

    /// Scatters a wind-animated GPU foliage layer (`0` ECS entities), returning scattered blade count.
    pub fn add_foliage_layer(&mut self, layer: RuntimeFoliageLayerDesc) -> usize {
        self.assets.add_foliage_layer(layer)
    }

    /// Registers an explicit distance-threshold LOD chain (`LOD1..LODn`) for `base_mesh_id`.
    pub fn register_mesh_lod_chain(&mut self, base_mesh_id: u32, lods: Vec<MeshLodStep>) {
        self.assets.register_mesh_lod_chain(base_mesh_id, lods);
    }

    /// Automatically decimates `base_mesh_id` into `distances_and_ratios` LOD levels and wires them.
    pub fn build_auto_lod_chain(
        &mut self,
        base_mesh_id: u32,
        distances_and_ratios: &[(f32, f32)],
    ) -> Vec<u32> {
        self.assets
            .build_auto_lod_chain(base_mesh_id, distances_and_ratios)
    }

    /// Spawns a live 3D GPU-instanced curl-noise VFX particle emitter (`0` ECS entities).
    pub fn spawn_vfx_emitter(&mut self, desc: RuntimeVfxEmitterDesc) -> u32 {
        self.assets.spawn_vfx_emitter(desc)
    }

    /// Triggers an immediate burst of `count` 3D particles on `emitter_id`.
    pub fn emit_vfx_burst(&mut self, emitter_id: u32, count: usize) -> usize {
        self.assets.emit_vfx_burst(emitter_id, count)
    }

    /// Updates the world-space emission origin of `emitter_id`.
    pub fn set_vfx_emitter_origin(&mut self, emitter_id: u32, origin: Vec3) -> bool {
        self.assets.set_vfx_emitter_origin(emitter_id, origin)
    }

    /// Removes all active 3D VFX emitters.
    pub fn clear_vfx_emitters(&mut self) {
        self.assets.clear_vfx_emitters();
    }

    /// Sets the dynamic 3D internal resolution scale (`0.50..=1.0`, default `1.0`) upsampled via
    /// GPU `FSR 1.0 EASU + RCAS` before crisp native-resolution `UI`/`Sprites`/`MSDF` compositing.
    pub fn set_render_scale(&mut self, scale: f32) {
        self.assets.set_render_scale(scale);
    }

    /// Returns the active 3D internal resolution scale (`0.50..=1.0`).
    #[must_use]
    pub const fn render_scale(&self) -> f32 {
        self.assets.render_scale()
    }

    /// Sets the `FSR RCAS` contrast-adaptive sharpening strength (`0.0..=1.0`, default `0.25`).
    pub fn set_fsr_sharpness(&mut self, sharpness: f32) {
        self.assets.set_fsr_sharpness(sharpness);
    }

    /// Sets the per-frame GPU texture/material streaming upload byte budget (`AST-009`).
    pub fn set_streaming_upload_budget_bytes(&mut self, bytes_per_frame: usize) {
        self.assets
            .set_streaming_upload_budget_bytes(bytes_per_frame);
    }

    /// Spawns a dynamic omnidirectional [`PointLight`] entity consumed by GPU `ReSTIR DI` & volumetrics (`REN-003`, `REN-M04`).
    pub fn spawn_point_light(&mut self, position: Vec3, light: PointLight) -> Entity {
        let entity = self.world.spawn();
        let tick = self.world.tick;
        self.world
            .transforms
            .insert_tracked(entity, Transform::from_position(position), tick);
        self.world.point_lights.insert_tracked(entity, light, tick);
        entity
    }

    /// Spawns a dynamic directional cone [`SpotLight`] entity oriented along `direction` (`REN-003`, `REN-M04`).
    pub fn spawn_spot_light(
        &mut self,
        position: Vec3,
        direction: Vec3,
        light: SpotLight,
    ) -> Entity {
        let entity = self.world.spawn();
        let tick = self.world.tick;
        self.world.transforms.insert_tracked(
            entity,
            Transform {
                position,
                rotation: orient_forward_neg_z(direction),
                scale: Vec3::ONE,
            },
            tick,
        );
        self.world.spot_lights.insert_tracked(entity, light, tick);
        entity
    }

    /// Extracts a glTF 2.0 `.glb` mesh, clusterizes it into GPU meshlets, spawns a lit ECS
    /// entity, and optionally attaches it under `scene`'s root (`ENT-010` `SceneRoot` parity).
    ///
    /// # Errors
    /// Returns [`monorok_assets::AssetError`] if `.glb` decoding or meshlet clusterization fails.
    #[cfg(feature = "assets")]
    pub fn spawn_glb_bundle(
        &mut self,
        glb_bytes: &[u8],
        name: impl Into<String>,
        root_transform: Transform,
        meshlet_asset_id: u32,
        scene: Option<&mut monorok_scene::Scene>,
    ) -> Result<SpawnedGlbBundle, monorok_assets::AssetError> {
        let mesh = crate::assets::extract_glb_mesh(glb_bytes)?;
        let clusters = monorok_assets::build_meshlets(&mesh.positions, &mesh.indices)?;
        self.assets.insert_mesh(
            meshlet_asset_id,
            RuntimeMeshAsset {
                positions: mesh.positions.iter().map(|p| [p.x, p.y, p.z]).collect(),
                normals: mesh.normals.iter().map(|n| [n.x, n.y, n.z]).collect(),
                uvs: mesh.uvs.iter().map(|uv| [uv.x, uv.y]).collect(),
                indices: mesh.indices.clone(),
                deformable: !mesh.joint_weights.is_empty(),
            },
        );
        let entity = self.world.spawn();
        let tick = self.world.tick;
        self.world
            .transforms
            .insert_tracked(entity, root_transform, tick);
        self.world.renderables.insert_tracked(
            entity,
            Renderable {
                meshlet_asset_id,
                material_slot: 0,
                cast_shadows: true,
                visible: true,
                culled: false,
            },
            tick,
        );
        let scene_node_id = if let Some(sc) = scene {
            let node_id = sc
                .add_child_node(0, name, root_transform, Some(entity))
                .ok();
            sc.propagate_transforms(Some(&mut self.world));
            node_id
        } else {
            None
        };
        Ok(SpawnedGlbBundle {
            entity,
            scene_node_id,
            meshlet_count: clusters.len(),
            triangle_count: mesh.indices.len() / 3,
        })
    }

    /// Spawns a full multi-node glTF 2.0 `.glb` hierarchy into the ECS `World` and optional
    /// [`monorok_scene::Scene`], preserving parent-child transforms, PBR materials, AND automatically
    /// registering [`crate::RuntimeSkinnedRig`]s so animated `.glb` characters deform & refit GPU `BLAS`es
    /// every frame (`ENT-010`, `AST-001`, `ANIM-001`..`ANIM-003`).
    ///
    /// # Errors
    /// Returns [`monorok_assets::AssetError`] if `.glb` scene extraction or meshlet clusterization fails.
    #[cfg(feature = "assets")]
    #[allow(clippy::too_many_lines)]
    pub fn spawn_glb_scene_hierarchy(
        &mut self,
        glb_bytes: &[u8],
        root_transform: Transform,
        base_meshlet_asset_id: u32,
        mut scene: Option<&mut monorok_scene::Scene>,
    ) -> Result<SpawnedGlbSceneHierarchy, monorok_assets::AssetError> {
        let extracted = crate::assets::extract_glb_scene(glb_bytes)?;
        let has_skin = !extracted.skins.is_empty();
        #[cfg(feature = "animation")]
        let converted_anim = convert_glb_skin_and_animations_with_remap(&extracted);

        for (mi, m) in extracted.meshes.iter().enumerate() {
            let _ = monorok_assets::build_meshlets(&m.positions, &m.indices)?;
            let mesh_id = base_meshlet_asset_id + (mi as u32);
            self.assets.insert_mesh(
                mesh_id,
                RuntimeMeshAsset {
                    positions: m.positions.iter().map(|p| [p.x, p.y, p.z]).collect(),
                    normals: m.normals.iter().map(|n| [n.x, n.y, n.z]).collect(),
                    uvs: m.uvs.iter().map(|uv| [uv.x, uv.y]).collect(),
                    indices: m.indices.clone(),
                    deformable: has_skin || !m.joint_weights.is_empty(),
                },
            );

            #[cfg(feature = "animation")]
            if let Some((ref skel, ref clips, ref joint_remap)) = converted_anim {
                if !clips.is_empty() && !skel.is_empty() {
                    let default_bone = (skel.len() - 1) as u16;
                    let bind_vertices: Vec<monorok_anim::SkinVertex> = m
                        .positions
                        .iter()
                        .enumerate()
                        .map(|(vi, &pos)| {
                            let j = m.joint_indices.get(vi).copied().map_or(
                                [default_bone, 0, 0, 0],
                                |raw| {
                                    [
                                        joint_remap
                                            .get(usize::from(raw[0]))
                                            .copied()
                                            .unwrap_or(raw[0]),
                                        joint_remap
                                            .get(usize::from(raw[1]))
                                            .copied()
                                            .unwrap_or(raw[1]),
                                        joint_remap
                                            .get(usize::from(raw[2]))
                                            .copied()
                                            .unwrap_or(raw[2]),
                                        joint_remap
                                            .get(usize::from(raw[3]))
                                            .copied()
                                            .unwrap_or(raw[3]),
                                    ]
                                },
                            );
                            let w = m
                                .joint_weights
                                .get(vi)
                                .map_or([1.0, 0.0, 0.0, 0.0], |v| [v.x, v.y, v.z, v.w]);
                            monorok_anim::SkinVertex {
                                bind_position: pos,
                                bone_indices: j,
                                bone_weights: w,
                            }
                        })
                        .collect();
                    let bind_normals: Vec<Vec3> = (0..m.positions.len())
                        .map(|vi| m.normals.get(vi).copied().unwrap_or(Vec3::Y))
                        .collect();
                    let vtx_count = bind_vertices.len();
                    self.assets
                        .register_skinned_rig(monorok_scene::RuntimeSkinnedRig {
                            mesh_asset_id: mesh_id,
                            bind_vertices,
                            bind_normals,
                            skeleton: skel.clone(),
                            clips: clips.clone(),
                            active_clip: 0,
                            playback_speed: 1.0,
                            looping: true,
                            playing: true,
                            time_sec: 0.0,
                            dual_buffer: monorok_anim::DualSkinnedMeshBuffer::with_vertex_count(
                                vtx_count,
                            ),
                        });
                }
            }
        }

        let mat_base_offset = self.assets.material_count() as u32;
        for gm in &extracted.materials {
            let _ = self.assets.register_material(RuntimeMaterialDesc {
                base_color: [
                    gm.base_color_factor.x,
                    gm.base_color_factor.y,
                    gm.base_color_factor.z,
                    gm.base_color_factor.w,
                ],
                emissive: [
                    gm.emissive_factor.x,
                    gm.emissive_factor.y,
                    gm.emissive_factor.z,
                ],
                metallic: gm.metallic_factor,
                roughness: gm.roughness_factor,
                uv_scale: 1.0,
                alpha_cutoff: if gm.base_color_factor.w < 0.99 {
                    0.5
                } else {
                    0.0
                },
                ..RuntimeMaterialDesc::default()
            });
        }

        let mut entities = Vec::with_capacity(extracted.nodes.len());
        let mut scene_node_ids = Vec::new();
        let mut stack: Vec<(usize, Transform, u32)> = extracted
            .root_nodes
            .iter()
            .rev()
            .map(|&r| (r, root_transform, 0u32))
            .collect();

        while let Some((n_idx, parent_world_tr, parent_scene_id)) = stack.pop() {
            let Some(node) = extracted.nodes.get(n_idx) else {
                continue;
            };
            let local_tr = Transform {
                position: node.translation,
                rotation: node.rotation,
                scale: node.scale,
            };
            let world_tr = parent_world_tr.mul_transform(&local_tr);
            let e = self.world.spawn();
            let tick = self.world.tick;
            self.world.transforms.insert_tracked(e, world_tr, tick);
            if let Some(m_idx) = node.mesh_index {
                self.world.renderables.insert_tracked(
                    e,
                    Renderable {
                        meshlet_asset_id: base_meshlet_asset_id + (m_idx as u32),
                        material_slot: node
                            .material_index
                            .map_or(0, |mi| mat_base_offset + (mi as u32)),
                        cast_shadows: true,
                        visible: true,
                        culled: false,
                    },
                    tick,
                );
            }
            entities.push(e);

            let this_scene_id = if let Some(sc) = scene.as_deref_mut() {
                let effective_local = if parent_scene_id == 0 {
                    world_tr
                } else {
                    local_tr
                };
                let sid = sc
                    .add_child_node(parent_scene_id, node.name.clone(), effective_local, Some(e))
                    .unwrap_or(0);
                scene_node_ids.push(sid);
                sid
            } else {
                0
            };

            for &child_idx in node.children.iter().rev() {
                stack.push((child_idx, world_tr, this_scene_id));
            }
        }
        if let Some(sc) = scene {
            sc.propagate_transforms(Some(&mut self.world));
        }

        let skeleton_joint_count = extracted.skins.first().map_or(0, |s| s.joints.len());
        Ok(SpawnedGlbSceneHierarchy {
            entities,
            scene_node_ids,
            material_count: extracted.materials.len(),
            skeleton_joint_count,
            animation_clip_count: extracted.animations.len(),
        })
    }

    /// Selects the active animation clip, speed, and looping mode on a spawned rigged `.glb` mesh (`ANIM-002`).
    #[cfg(feature = "animation")]
    pub fn set_mesh_animation_clip(
        &mut self,
        meshlet_asset_id: u32,
        clip_index: usize,
        playback_speed: f32,
        looping: bool,
    ) -> bool {
        self.assets
            .set_skinned_animation(meshlet_asset_id, clip_index, playback_speed, looping)
    }

    /// Emits visible, flipbook-animated, depth-sorted textured [`monorok_ui::TilemapLayer`] sprites
    /// into `self.sprite_batcher` for GPU compositing (`REN-L01`).
    #[cfg(feature = "ui")]
    #[allow(clippy::too_many_arguments)]
    pub fn draw_tilemap_layer(
        &mut self,
        layer: &monorok_ui::TilemapLayer,
        projection: monorok_ui::TilemapProjection,
        tile_size: monorok_core::Vec2,
        view_min: monorok_core::Vec2,
        view_max: monorok_core::Vec2,
        time_secs: f32,
        atlas_cols: u32,
        atlas_rows: u32,
    ) -> usize {
        layer.emit_visible_sprites(
            projection,
            tile_size,
            view_min,
            view_max,
            time_secs,
            atlas_cols,
            atlas_rows,
            &mut self.sprite_batcher,
        )
    }

    pub fn translate(&mut self, entity: Entity, delta: Vec3) {
        let tick = self.world.tick;
        if let Some(tr) = self.world.transforms.get_mut_tracked(entity, tick) {
            tr.position += delta;
        }
    }

    #[must_use]
    pub fn position(&self, entity: Entity) -> Vec3 {
        self.world
            .entity(entity)
            .map_or(Vec3::ZERO, monorok_ecs::EntityView::position)
    }

    #[must_use]
    pub fn axis(&self, action: ActionId) -> f32 {
        self.current_input.axis_f32(action)
    }

    #[must_use]
    pub fn just_pressed(&self, action: ActionId) -> bool {
        self.current_input.just_pressed(action)
    }

    /// Raw per-frame mouse motion `(dx, dy)` for FPS mouselook and 6-DOF flight (`PLAT-002`).
    #[must_use]
    pub const fn mouse_delta(&self) -> (f32, f32) {
        self.raw_input.mouse_delta
    }

    /// Vertical mouse wheel scroll delta for camera zoom / weapon cycling (`PLAT-002`).
    #[must_use]
    pub const fn scroll_delta(&self) -> f32 {
        self.raw_input.mouse_wheel_y
    }

    /// Client-area cursor position in pixels `(x, y)` for RTS box-select & isometric tile picking.
    #[must_use]
    pub const fn cursor_position_px(&self) -> (f32, f32) {
        self.raw_input.cursor_position
    }

    /// Normalized `[0.0, 1.0]` client-area cursor UV `(u, v)`.
    #[must_use]
    pub const fn cursor_uv(&self) -> (f32, f32) {
        self.raw_input.cursor_uv
    }

    /// Ordered per-frame hardware input events (`TextInput(char)`, `MouseButtonPressed`, `KeyPressed`, etc.).
    #[must_use]
    pub fn input_events(&self) -> &[monorok_input::InputEvent] {
        self.raw_input.events()
    }

    #[must_use]
    pub fn is_key_down(&self, key: KeyCode) -> bool {
        self.raw_input.is_key_down(key)
    }

    /// Returns `true` only on the frame `key` transitioned from up to down.
    #[must_use]
    pub fn key_just_pressed(&self, key: KeyCode) -> bool {
        self.raw_input.key_just_pressed(key)
    }

    /// Returns `true` only on the frame `key` transitioned from down to up.
    #[must_use]
    pub fn key_just_released(&self, key: KeyCode) -> bool {
        self.raw_input.key_just_released(key)
    }

    #[must_use]
    pub fn is_mouse_down(&self, button: monorok_input::MouseButton) -> bool {
        self.raw_input.is_mouse_down(button)
    }

    /// Returns `true` only on the frame `button` was initially pressed.
    #[must_use]
    pub fn mouse_just_pressed(&self, button: monorok_input::MouseButton) -> bool {
        self.raw_input.mouse_just_pressed(button)
    }

    /// Returns `true` only on the frame `button` was released.
    #[must_use]
    pub fn mouse_just_released(&self, button: monorok_input::MouseButton) -> bool {
        self.raw_input.mouse_just_released(button)
    }

    /// Evaluates a digital 1D axis in `[-1.0, 1.0]` from opposing `negative` and `positive` keys.
    #[must_use]
    pub fn axis_1d(&self, negative: KeyCode, positive: KeyCode) -> f32 {
        self.raw_input.axis_1d(negative, positive)
    }

    /// Evaluates a unit-clamped 2D axis vector from four directional keys.
    #[must_use]
    pub fn axis_2d(
        &self,
        neg_x: KeyCode,
        pos_x: KeyCode,
        neg_y: KeyCode,
        pos_y: KeyCode,
    ) -> monorok_core::Vec2 {
        self.raw_input.axis_2d(neg_x, pos_x, neg_y, pos_y)
    }

    /// Unit-clamped 2D movement vector combining `WASD` and Arrow keys (`A/Left=-X`, `D/Right=+X`, `W/Up=-Y`, `S/Down=+Y`).
    #[must_use]
    pub fn wasd_or_arrows_2d(&self) -> monorok_core::Vec2 {
        self.raw_input.wasd_or_arrows_2d()
    }

    /// Current window client dimensions `(width, height)` in pixels.
    #[must_use]
    pub const fn window_size(&self) -> (u32, u32) {
        self.window_extent
    }

    /// Latest non-blocking GPU pass timestamp breakdown & culling telemetry (`PROF-002`, `TOOL-005`).
    #[must_use]
    pub const fn last_gpu_timings(&self) -> GpuFrameTimings {
        self.gpu_timings
    }

    /// Confines and hides the OS cursor inside the active window (`FPS` / `6-DOF` spaceflight).
    pub fn set_cursor_locked(&mut self, locked: bool) {
        self.window_control.cursor_locked = locked;
    }

    #[must_use]
    pub const fn is_cursor_locked(&self) -> bool {
        self.window_control.cursor_locked
    }

    /// Shows or hides the OS cursor inside the client area without locking mouse movement (RTS/custom cursors).
    pub fn set_cursor_visible(&mut self, visible: bool) {
        self.window_control.cursor_visible = visible;
    }

    #[must_use]
    pub const fn is_cursor_visible(&self) -> bool {
        self.window_control.cursor_visible
    }

    /// Toggles borderless fullscreen mode at runtime (`Alt+Enter` is also handled automatically).
    pub fn set_borderless_fullscreen(&mut self, fullscreen: bool) {
        self.window_control.borderless_fullscreen = fullscreen;
    }

    #[must_use]
    pub const fn is_borderless_fullscreen(&self) -> bool {
        self.window_control.borderless_fullscreen
    }

    /// Updates the OS window title bar on the next frame pump.
    pub fn set_window_title(&mut self, title: impl Into<String>) {
        self.window_control.set_window_title(title);
    }

    /// Cleanly terminates the active `run_windowed` loop at the end of the current frame.
    pub fn request_quit(&mut self) {
        self.window_control.request_quit();
    }

    /// Captures and saves the next rendered RGBA8 frame as a PNG image at `path`.
    pub fn request_screenshot(&mut self, path: impl Into<std::path::PathBuf>) {
        self.window_control.request_screenshot(path);
    }

    /// Emits a coupled physics -> GPU surface interaction stamp (3D expanding water wave packet
    /// in rain or compressed glazed track in snow) evaluated by hardware ray tracing (`REN-M10`).
    pub fn push_surface_stamp(&mut self, stamp: SurfaceInteractionStamp) {
        self.assets.push_surface_stamp(stamp);
    }

    /// Decodes a PNG image and registers it into `self.assets` for 3D PBR materials and 2D
    /// [`monorok_ui::SpriteBatcher`] / [`monorok_ui::TilemapLayer`] quads (`AST-001`).
    ///
    /// # Errors
    /// Returns [`monorok_assets::AssetError`] if PNG decoding fails.
    #[cfg(feature = "assets")]
    pub fn load_png_texture(
        &mut self,
        png_bytes: &[u8],
    ) -> Result<u32, monorok_assets::AssetError> {
        let img = crate::assets::decode_png_to_rgba8(png_bytes)?;
        Ok(self
            .assets
            .register_rgba8_texture(img.width, img.height, img.rgba))
    }

    /// Decodes a baseline JPEG image and registers it into `self.assets` (`AST-001`).
    ///
    /// # Errors
    /// Returns [`monorok_assets::AssetError`] if JPEG decoding fails.
    #[cfg(feature = "assets")]
    pub fn load_jpeg_texture(
        &mut self,
        jpg_bytes: &[u8],
    ) -> Result<u32, monorok_assets::AssetError> {
        let img = crate::assets::decode_jpeg_to_rgba8(jpg_bytes)?;
        Ok(self
            .assets
            .register_rgba8_texture(img.width, img.height, img.rgba))
    }

    /// Registers a mono 48 kHz PCM clip for playback via [`Self::play_sfx_2d`] / [`Self::play_sfx_3d`].
    #[cfg(feature = "audio")]
    pub fn register_audio_pcm_48k(&mut self, mono_pcm: Vec<f32>) -> audio_bridge::AudioClipId {
        self.audio.register_pcm_48k(mono_pcm)
    }

    /// Registers an interleaved stereo (L, R) 48 kHz PCM clip for 2D `Music` / `Ambient` loops.
    #[cfg(feature = "audio")]
    pub fn register_audio_stereo_pcm_48k(
        &mut self,
        stereo_lr_pcm: Vec<f32>,
    ) -> audio_bridge::AudioClipId {
        self.audio.register_stereo_pcm_48k(stereo_lr_pcm)
    }

    /// Replaces the mono 48 kHz PCM buffer of an existing `AudioClipId` slot in place.
    #[cfg(feature = "audio")]
    pub fn replace_audio_pcm_48k(&mut self, id: audio_bridge::AudioClipId, mono_pcm: Vec<f32>) {
        self.audio.replace_pcm_48k(id, mono_pcm);
    }

    /// Replaces the interleaved stereo 48 kHz PCM buffer of an existing `AudioClipId` slot.
    #[cfg(feature = "audio")]
    pub fn replace_audio_stereo_pcm_48k(
        &mut self,
        id: audio_bridge::AudioClipId,
        stereo_lr_pcm: Vec<f32>,
    ) {
        self.audio.replace_stereo_pcm_48k(id, stereo_lr_pcm);
    }

    /// Decodes any `8/16/24/32-bit PCM` or `IEEE float` `.wav` file, resamples to 48 kHz mono,
    /// and registers it into the live audio bank (`AST-001`, `AUD-004`).
    ///
    /// # Errors
    /// Returns [`monorok_assets::AssetError`] if `.wav` parsing fails.
    #[cfg(all(feature = "audio", feature = "assets"))]
    pub fn load_wav_bytes(
        &mut self,
        wav_bytes: &[u8],
    ) -> Result<audio_bridge::AudioClipId, monorok_assets::AssetError> {
        self.audio.load_wav_bytes(wav_bytes)
    }

    /// Decodes an `OggS` audio stream, resamples to 48 kHz mono, and registers it (`AUD-004`).
    ///
    /// # Errors
    /// Returns [`monorok_assets::AssetError`] if `.ogg` decoding or CRC-32 validation fails.
    #[cfg(all(feature = "audio", feature = "assets"))]
    pub fn load_ogg_bytes(
        &mut self,
        ogg_bytes: &[u8],
    ) -> Result<audio_bridge::AudioClipId, monorok_assets::AssetError> {
        self.audio.load_ogg_bytes(ogg_bytes)
    }

    /// Triggers a non-spatial 2D sound effect on `AudioBus::Sfx` (`UI`, `HUD`, `RTS` alerts).
    #[cfg(feature = "audio")]
    pub fn play_sfx_2d(&mut self, clip: audio_bridge::AudioClipId, gain_db: f32) {
        self.audio.play_sfx_2d(clip, gain_db);
    }

    /// Triggers a non-spatial 2D sound on an explicit [`monorok_audio::AudioBus`].
    #[cfg(feature = "audio")]
    pub fn play_sfx_2d_on_bus(
        &mut self,
        clip: audio_bridge::AudioClipId,
        bus: monorok_audio::AudioBus,
        gain_db: f32,
    ) {
        self.audio.play_sfx_2d_on_bus(clip, bus, gain_db);
    }

    /// Triggers a non-spatial 2D voice clip on `AudioBus::Voice`.
    #[cfg(feature = "audio")]
    pub fn play_voice_2d(&mut self, clip: audio_bridge::AudioClipId, gain_db: f32) {
        self.audio.play_voice_2d(clip, gain_db);
    }

    /// Triggers a 3D spatialized voice clip on `AudioBus::Voice`.
    #[cfg(feature = "audio")]
    pub fn play_voice_3d(
        &mut self,
        clip: audio_bridge::AudioClipId,
        position: Vec3,
        velocity: Vec3,
        gain_db: f32,
    ) {
        self.audio.play_voice_3d(clip, position, velocity, gain_db);
    }

    /// Triggers a 3D spatialized sound effect with Woodworth ITD binaural panning & Doppler shift.
    #[cfg(feature = "audio")]
    pub fn play_sfx_3d(
        &mut self,
        clip: audio_bridge::AudioClipId,
        position: Vec3,
        velocity: Vec3,
        gain_db: f32,
    ) {
        self.audio.play_sfx_3d(clip, position, velocity, gain_db);
    }

    /// Triggers a pitch-varied 3D spatialized sound effect with portal diffraction & speed-of-sound delay.
    #[cfg(feature = "audio")]
    pub fn play_sfx_3d_pitched(
        &mut self,
        clip: audio_bridge::AudioClipId,
        position: Vec3,
        velocity: Vec3,
        gain_db: f32,
        pitch: f32,
    ) {
        self.audio
            .play_sfx_3d_pitched(clip, position, velocity, gain_db, pitch);
    }

    /// Starts or crossfades a looping background soundtrack on `AudioBus::Music` (`AUD-002`).
    #[cfg(feature = "audio")]
    pub fn play_music_loop(
        &mut self,
        clip: audio_bridge::AudioClipId,
        gain_db: f32,
        crossfade_sec: f32,
    ) {
        self.audio.play_music_loop(clip, gain_db, crossfade_sec);
    }

    /// Fades out and stops any active looping `AudioBus::Music` soundtrack (`AUD-002`).
    #[cfg(feature = "audio")]
    pub fn stop_music(&mut self, fade_out_sec: f32) {
        self.audio.stop_music(fade_out_sec);
    }

    /// Starts or crossfades a looping environmental bed on `AudioBus::Ambient` (`AUD-002`).
    #[cfg(feature = "audio")]
    pub fn play_ambient_loop(
        &mut self,
        clip: audio_bridge::AudioClipId,
        gain_db: f32,
        crossfade_sec: f32,
    ) {
        self.audio.play_ambient_loop(clip, gain_db, crossfade_sec);
    }

    /// Fades out and stops any active looping `AudioBus::Ambient` bed (`AUD-002`).
    #[cfg(feature = "audio")]
    pub fn stop_ambient(&mut self, fade_out_sec: f32) {
        self.audio.stop_ambient(fade_out_sec);
    }

    /// Adjusts submix bus gain (`Master`, `Music`, `Sfx`, `Voice`, `Ambient`) in decibels (`AUD-002`).
    #[cfg(feature = "audio")]
    pub fn set_bus_gain_db(&mut self, bus: monorok_audio::AudioBus, gain_db: f32) {
        self.audio.set_bus_gain_db(bus, gain_db);
    }

    /// Registers a 3D acoustic [`monorok_audio::ReverbZone3D`] volume (`Daggerfall` dungeons, `Noolith` rooms).
    #[cfg(feature = "audio")]
    pub fn add_reverb_zone(&mut self, zone: monorok_audio::ReverbZone3D) {
        self.audio.add_reverb_zone(zone);
    }

    /// Clears all active [`monorok_audio::ReverbZone3D`] volumes when unloading/switching scenes.
    #[cfg(feature = "audio")]
    pub fn clear_reverb_zones(&mut self) {
        self.audio.clear_reverb_zones();
    }

    /// Replaces the active level's 3D tunnel/doorway [`monorok_audio::AcousticPortal`] graph (`AUD-009`).
    #[cfg(feature = "audio")]
    pub fn set_acoustic_portals(&mut self, portals: Vec<monorok_audio::AcousticPortal>) {
        self.audio.set_acoustic_portals(portals);
    }

    /// Opens or closes an [`monorok_audio::AcousticPortal`] live (e.g. a sliding bulkhead/blast door!).
    #[cfg(feature = "audio")]
    pub fn set_acoustic_portal_open(&mut self, portal_id: u16, open: bool) {
        self.audio.set_acoustic_portal_open(portal_id, open);
    }
}
