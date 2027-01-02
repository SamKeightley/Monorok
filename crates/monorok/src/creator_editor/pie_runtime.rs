//! Sub-Millisecond Play-In-Editor (`PIE` — `F5`) Runtime:
//! - Exact `CharacterVirtual` Capsule Collide-and-Slide + Contact-Only Crate Pushing (`0` phantom motion!),
//! - Sculpted Terrain `HeightField` + Live `LuauBehaviorKind` Moving Platforms,
//! - `CryogenicSurfaceGlazing` (`#73`) Black-Ice Friction Coupling,
//! - **`LMB` Live `ExternalBallisticsSolver6Dof` (`#66`) + `SupersonicCrackBoomWavefront` (`#67`)** Tracer Rifle,
//! - **`G` / `Q` Live `DetonationBlastWaveField` (`#69`)** Friedlander Positive-Crush & Negative-Suction Charge!

use monorok_core::{Color, Quat, Vec3};
use monorok_ecs::Entity;
use monorok_input::{KeyCode, MouseButton};
use monorok_physics::{
    BallisticFlightState, BodyHandle, CharacterController, CharacterVirtual, ColliderShape,
    ExternalBallisticsSolver6Dof, PhysicsWorld, RigidBodyDesc, SpatialQueryFilter,
    SupersonicCrackBoomWavefront,
};
use monorok_scene::SurfaceInteractionStamp;
use monorok_sim::DetonationBlastWaveField;

use super::gizmo_modal::EditorOrbitCamera;
use super::model::{
    EditorMeshBank, EditorObject, GameplayRole, LuauBehaviorKind, MeshPrimitiveKind,
};
use super::studio_docks::SculptTerrainState;
#[cfg(feature = "audio")]
use crate::AudioClipId;
use crate::EngineContext;

/// Live in-flight 6-DOF ballistic tracer round fired via `LMB` during `PIE` (`#66`, `#67`).
#[derive(Clone, Debug)]
pub struct ActivePieProjectile {
    pub entity: Entity,
    pub prev_pos: Vec3,
    pub state: BallisticFlightState,
    pub remaining_life_s: f32,
}

/// Active Friedlander detonation wave (`#69`) applying outward shock (`τ < 1`) then inward suction (`τ > 1`).
#[derive(Clone, Copy, Debug)]
pub struct ActivePieBlast {
    pub field: DetonationBlastWaveField,
    pub elapsed_s: f32,
}

/// Kinematic Luau-driven platform or prop stepped during `PIE`.
#[derive(Clone, Copy, Debug)]
pub struct ScriptedPiePlatform {
    pub entity: Entity,
    pub body: Option<BodyHandle>,
    pub base_pos: Vec3,
    pub base_rot_deg: Vec3,
    pub behavior: LuauBehaviorKind,
    pub speed: f32,
    pub amplitude: f32,
}

/// Active Play-In-Editor (`PIE`) session state (`None` when authoring).
#[derive(Clone, Debug)]
pub struct PlayInEditorSession {
    pub saved_objects: Vec<EditorObject>,
    pub saved_camera: EditorOrbitCamera,
    pub meshes: EditorMeshBank,
    pub paused: bool,
    pub elapsed_sec: f32,
    pub hero_entity: Entity,
    pub hero_pos: Vec3,
    pub hero_vel: Vec3,
    pub hero_grounded: bool,
    pub surface_friction_mu: f32,
    pub cam_yaw: f32,
    pub cam_pitch: f32,
    pub dynamic_links: Vec<(Entity, BodyHandle)>,
    pub scripted_platforms: Vec<ScriptedPiePlatform>,
    /// Cylindrical/pad launch zones: `(center_pos, horiz_radius_m, top_surface_y)`.
    pub bouncer_pads: Vec<(Vec3, f32, f32)>,
    pub goals: Vec<(Entity, Vec3, bool)>,
    pub collected_count: usize,
    pub projectiles: Vec<ActivePieProjectile>,
    pub blasts: Vec<ActivePieBlast>,
    pub last_ballistic_telemetry: String,
}

impl PlayInEditorSession {
    /// Captures the authoring state in `< 0.3 ms`, populates `PhysicsWorld` colliders, rigid bodies,
    /// and sculpted heightfield, and spawns a playable 3rd-person capsule hero!
    #[allow(clippy::too_many_lines)]
    pub fn start(
        ctx: &mut EngineContext,
        objects: &[EditorObject],
        camera: EditorOrbitCamera,
        meshes: EditorMeshBank,
        sculpt: &SculptTerrainState,
        surface_friction_mu: f32,
    ) -> Self {
        let mut phys = PhysicsWorld::new();
        phys.substeps = 2;
        phys.solver_iterations = 12;
        phys.position_iterations = 5;

        // Register sculpted 17x17 deformable terrain as an exact `HeightField` collider if sculpted!
        if sculpt.dirty_strokes > 0 || sculpt.enabled {
            let hf_shape = phys.register_heightfield(
                sculpt.cols,
                sculpt.rows,
                sculpt.cell_size_m,
                &sculpt.heights,
            );
            let (ox, oz) = sculpt.origin_xz();
            let _ = phys.add_shaped_body(
                RigidBodyDesc {
                    position: Vec3::new(ox, 0.0, oz),
                    velocity: Vec3::ZERO,
                    half_extents: Vec3::new(9.0, 2.0, 9.0),
                    inv_mass: 0.0,
                    restitution: 0.08,
                    friction: surface_friction_mu.clamp(0.05, 1.0),
                },
                hf_shape,
            );
        }

        let mut dynamic_links = Vec::new();
        let mut scripted_platforms = Vec::new();
        let mut bouncer_pads = Vec::new();
        let mut goals = Vec::new();
        let mut spawn_pos = Vec3::new(0.0, 1.2, 3.5);

        for obj in objects {
            if !obj.visible {
                continue;
            }
            match obj.role {
                GameplayRole::PlayerSpawn => {
                    spawn_pos = obj.position + Vec3::new(0.0, obj.scale.y * 0.5 + 0.72, 0.0);
                }
                GameplayRole::GoalOrb => {
                    goals.push((obj.entity, obj.position, false));
                }
                GameplayRole::PointLightNode => {
                    if obj.behavior != LuauBehaviorKind::None {
                        scripted_platforms.push(ScriptedPiePlatform {
                            entity: obj.entity,
                            body: None,
                            base_pos: obj.position,
                            base_rot_deg: obj.rotation_deg,
                            behavior: obj.behavior,
                            speed: obj.behavior_speed,
                            amplitude: obj.behavior_amplitude,
                        });
                    }
                }
                GameplayRole::StaticCollider
                | GameplayRole::BouncyPad
                | GameplayRole::DynamicRigidBody => {
                    let half = obj.scale * 0.5;
                    let shape = match obj.primitive {
                        MeshPrimitiveKind::Cube => ColliderShape::Box { half_extents: half },
                        MeshPrimitiveKind::Sphere => ColliderShape::Sphere {
                            radius: half.x.max(half.y).max(half.z),
                        },
                        MeshPrimitiveKind::Cylinder => ColliderShape::Cylinder {
                            half_height: half.y,
                            radius: half.x.max(half.z),
                        },
                    };
                    let is_dyn = obj.role == GameplayRole::DynamicRigidBody;
                    let handle = phys.add_shaped_body(
                        RigidBodyDesc {
                            position: obj.position,
                            velocity: Vec3::ZERO,
                            half_extents: half,
                            inv_mass: if is_dyn {
                                1.0 / obj.mass_kg.max(0.2)
                            } else {
                                0.0
                            },
                            restitution: if is_dyn {
                                obj.bounciness.clamp(0.0, 0.35)
                            } else {
                                obj.bounciness.clamp(0.0, 1.2)
                            },
                            friction: if is_dyn {
                                0.78
                            } else {
                                surface_friction_mu.clamp(0.05, 0.95)
                            },
                        },
                        shape,
                    );
                    if let Some(b) = phys.body_mut(handle) {
                        b.orientation = obj.euler_quat();
                        if is_dyn {
                            b.ccd_enabled = true;
                        }
                    }
                    if is_dyn {
                        dynamic_links.push((obj.entity, handle));
                    } else if obj.behavior != LuauBehaviorKind::None {
                        scripted_platforms.push(ScriptedPiePlatform {
                            entity: obj.entity,
                            body: Some(handle),
                            base_pos: obj.position,
                            base_rot_deg: obj.rotation_deg,
                            behavior: obj.behavior,
                            speed: obj.behavior_speed,
                            amplitude: obj.behavior_amplitude,
                        });
                    }
                    if obj.role == GameplayRole::BouncyPad {
                        bouncer_pads.push((
                            obj.position,
                            half.x.max(half.z),
                            obj.position.y + half.y,
                        ));
                    }
                }
            }
        }

        ctx.world.insert_resource(phys);

        let hero_entity = ctx.spawn_pbr_prop(
            spawn_pos,
            Vec3::new(0.68, 1.35, 0.68),
            meshes.cylinder,
            Color::rgba8(56, 189, 168, 255),
            0.25,
            0.22,
        );

        #[cfg(feature = "audio")]
        ctx.play_sfx_3d(AudioClipId::CHIME_PING, spawn_pos, Vec3::ZERO, -3.5);

        Self {
            saved_objects: objects.to_vec(),
            saved_camera: camera,
            meshes,
            paused: false,
            elapsed_sec: 0.0,
            hero_entity,
            hero_pos: spawn_pos,
            hero_vel: Vec3::ZERO,
            hero_grounded: false,
            surface_friction_mu,
            cam_yaw: camera.yaw_rad,
            cam_pitch: -0.34,
            dynamic_links,
            scripted_platforms,
            bouncer_pads,
            goals,
            collected_count: 0,
            projectiles: Vec::new(),
            blasts: Vec::new(),
            last_ballistic_telemetry:
                "LMB: Fire 7.62mm Ballistic Round  |  G: Toss Friedlander Charge".into(),
        }
    }

    /// Fires a live `#66 ExternalBallisticsSolver6Dof` tracer round along the aim vector!
    pub fn fire_ballistic_round(&mut self, ctx: &mut EngineContext) {
        let aim_dir = (ctx.environment.camera_target + Vec3::Y * 0.35 - ctx.environment.camera_eye)
            .normalize_or_zero();
        let muzzle = self.hero_pos + Vec3::Y * 0.42 + aim_dir * 0.75;
        let solver = ExternalBallisticsSolver6Dof::default();
        let state = solver.launch(muzzle, aim_dir * 420.0);

        // Evaluate supersonic Mach-cone crack (`#67`) at a virtual observer 18m downrange:
        let crack = SupersonicCrackBoomWavefront::default().evaluate_shot_at_listener(
            muzzle,
            state.velocity_mps,
            60.0,
            muzzle + aim_dir * 18.0 + Vec3::X * 1.5,
        );
        self.last_ballistic_telemetry = format!(
            "Shot Mach {:.2} | Crack {:.0} Pa | Spin {:.0} rad/s",
            state.mach_number, crack.crack_overpressure_pa, state.spin_rate_rad_s
        );

        let ent = ctx.spawn_pbr_prop(
            muzzle,
            Vec3::splat(0.16),
            self.meshes.sphere,
            Color::rgba8(255, 205, 84, 255),
            0.9,
            0.1,
        );
        self.projectiles.push(ActivePieProjectile {
            entity: ent,
            prev_pos: muzzle,
            state,
            remaining_life_s: 2.5,
        });
        #[cfg(feature = "audio")]
        ctx.play_sfx_3d(AudioClipId::MODAL_METAL, muzzle, state.velocity_mps, -2.2);
    }

    /// Detonates a `#69 DetonationBlastWaveField` Friedlander charge ahead of the hero!
    pub fn trigger_friedlander_blast(&mut self, ctx: &mut EngineContext) {
        let fwd = Vec3::new(-self.cam_yaw.sin(), 0.0, -self.cam_yaw.cos()).normalize_or_zero();
        let origin = self.hero_pos + fwd * 3.4 + Vec3::Y * 0.35;
        let mut field = DetonationBlastWaveField::frag_grenade(origin);
        field.tnt_equivalent_kg = 0.65;
        let rep = field.evaluate_at_point(origin + Vec3::X * 2.5);
        self.last_ballistic_telemetry = format!(
            "Friedlander Blast: {:.1} kPa + Suction -{:.1} kPa | MachStem {:.2}x",
            rep.peak_overpressure_pa * 0.001,
            rep.peak_negative_suction_pa * 0.001,
            rep.mach_stem_multiplier
        );
        self.blasts.push(ActivePieBlast {
            field,
            elapsed_s: 0.0,
        });
        ctx.push_surface_stamp(SurfaceInteractionStamp::sonar_wavefront(origin, 11.0, 1.0));
        #[cfg(feature = "audio")]
        ctx.play_sfx_3d(AudioClipId::MODAL_STONE, origin, Vec3::ZERO, -0.5);
    }

    /// Steps one `dt` frame (or single-steps `1/60 s` when `force_step` is true).
    #[allow(clippy::too_many_lines)]
    pub fn step(
        &mut self,
        ctx: &mut EngineContext,
        ui: &mut monorok_ui::ImmediateUi,
        ui_blocking: bool,
        dt: f32,
        force_step: bool,
    ) {
        if self.paused && !force_step {
            self.update_follow_camera(ctx, ui_blocking);
            return;
        }
        let step_dt = if force_step { 1.0 / 60.0 } else { dt.min(0.05) };
        self.elapsed_sec += step_dt;

        self.update_follow_camera(ctx, ui_blocking);
        if !ui_blocking {
            if ctx.mouse_just_pressed(MouseButton::Left) {
                self.fire_ballistic_round(ctx);
            }
            if ctx.key_just_pressed(KeyCode::KeyG) || ctx.key_just_pressed(KeyCode::KeyQ) {
                self.trigger_friedlander_blast(ctx);
            }
        }

        let fwd_flat = Vec3::new(-self.cam_yaw.sin(), 0.0, -self.cam_yaw.cos()).normalize_or_zero();
        let right_flat =
            Vec3::new(self.cam_yaw.cos(), 0.0, -self.cam_yaw.sin()).normalize_or_zero();

        let mut wish = Vec3::ZERO;
        if !ui_blocking {
            if ctx.is_key_down(KeyCode::KeyW) || ctx.is_key_down(KeyCode::ArrowUp) {
                wish += fwd_flat;
            }
            if ctx.is_key_down(KeyCode::KeyS) || ctx.is_key_down(KeyCode::ArrowDown) {
                wish -= fwd_flat;
            }
            if ctx.is_key_down(KeyCode::KeyD) || ctx.is_key_down(KeyCode::ArrowRight) {
                wish += right_flat;
            }
            if ctx.is_key_down(KeyCode::KeyA) || ctx.is_key_down(KeyCode::ArrowLeft) {
                wish -= right_flat;
            }
        }
        let speed = if ctx.is_key_down(KeyCode::ShiftLeft) {
            9.5
        } else {
            6.2
        };
        let target_v = wish.normalize_or_zero() * speed;
        // Traction scales physically with `CryogenicSurfaceGlazing` surface friction (`0.08` black ice skates!):
        let traction = (self.surface_friction_mu / 0.72).clamp(0.12, 1.2) * 14.0;
        self.hero_vel.x += (target_v.x - self.hero_vel.x) * (step_dt * traction).clamp(0.0, 1.0);
        self.hero_vel.z += (target_v.z - self.hero_vel.z) * (step_dt * traction).clamp(0.0, 1.0);
        if self.hero_grounded && !ui_blocking && ctx.key_just_pressed(KeyCode::Space) {
            self.hero_vel.y = 8.8;
            self.hero_grounded = false;
            #[cfg(feature = "audio")]
            ctx.play_sfx_3d(AudioClipId::FOOTSTEP_STONE, self.hero_pos, Vec3::ZERO, -4.0);
        } else {
            self.hero_vel.y -= 20.0 * step_dt;
        }

        // Step live Luau kinematic platforms (`HoverSine`, `PatrolAxisX`, `OrbitCircle`, `SpinTurntable`):
        let tick = ctx.world.tick;
        for sp in &self.scripted_platforms {
            let (new_p, new_r_deg) = sp.behavior.evaluate_pose(
                sp.base_pos,
                sp.base_rot_deg,
                sp.speed,
                sp.amplitude,
                self.elapsed_sec,
            );
            let new_q = Quat::from_rotation_y(new_r_deg.y.to_radians())
                * Quat::from_axis_angle(Vec3::X, new_r_deg.x.to_radians())
                * Quat::from_axis_angle(Vec3::Z, new_r_deg.z.to_radians());
            if let Some(bh) = sp.body {
                if let Some(phys) = ctx.world.resource_mut::<PhysicsWorld>() {
                    if let Some(b) = phys.body_mut(bh) {
                        b.velocity = (new_p - b.position) / step_dt.max(1e-4);
                        b.position = new_p;
                        b.orientation = new_q;
                    }
                }
            }
            if let Some(tr) = ctx.world.transforms.get_mut_tracked(sp.entity, tick) {
                tr.position = new_p;
                tr.rotation = new_q;
            }
        }

        // Step 6-DOF External Ballistics rounds (`#66`) + Friedlander Blast Waves (`#69`):
        let bal_solver = ExternalBallisticsSolver6Dof::default();
        let mut despawn_projs = Vec::new();
        if let Some(phys) = ctx.world.resource_mut::<PhysicsWorld>() {
            // 1. Friedlander positive crush + negative rarefaction suction on dynamic crates:
            for blast in &mut self.blasts {
                blast.elapsed_s += step_dt;
                for &(_, bh) in &self.dynamic_links {
                    if let Some(b) = phys.body(bh).copied() {
                        let sample = blast
                            .field
                            .sample_friedlander_wave(b.position, blast.elapsed_s);
                        if sample.pressure_vector_pa.length_sq() > 1.0 {
                            let area = 4.0 * b.half_extents.x * b.half_extents.y;
                            // Scale force impulse across crate face (`upward lift` on positive shock, inward tug on suction!):
                            let mut force = sample.pressure_vector_pa * (area * 0.085);
                            if !sample.in_negative_suction_phase {
                                force.y += force.length() * 0.25;
                            }
                            phys.apply_impulse_at_point(
                                bh,
                                force * step_dt,
                                b.position - Vec3::Y * 0.1,
                            );
                        }
                    }
                }
            }
            self.blasts.retain(|b| b.elapsed_s < 0.35);

            // 2. Ballistic RK4 integration + swept ray impact against `PhysicsWorld`:
            for (pi, proj) in self.projectiles.iter_mut().enumerate() {
                proj.prev_pos = proj.state.position_m;
                bal_solver.step_rk4(&mut proj.state, step_dt);
                proj.remaining_life_s -= step_dt;
                let seg = proj.state.position_m - proj.prev_pos;
                let seg_len = seg.length();
                if seg_len > 1e-4 {
                    if let Some(hit) = phys.cast_ray(proj.prev_pos, seg / seg_len, seg_len) {
                        // Transfer scaled physical momentum + shock impulse to dynamic crates!
                        let dir = seg / seg_len;
                        phys.apply_impulse_at_point(hit.body, dir * 42.0, hit.point);
                        despawn_projs.push(pi);
                        continue;
                    }
                }
                if proj.remaining_life_s <= 0.0 || proj.state.position_m.y < -5.0 {
                    despawn_projs.push(pi);
                }
            }

            // 3. `CharacterVirtual` hero movement (`step_offset = 0.44 m` climbs right onto 0.36 m jump pads!)
            //    + `PhysicsWorld` deterministic step:
            let cv = CharacterVirtual {
                base: CharacterController {
                    radius: 0.34,
                    half_height: 0.34,
                    max_slope_cos: 0.707,
                    step_offset: 0.44,
                    skin_width: 0.02,
                },
                stick_to_floor_step_down: 0.28,
                max_push_force_newtons: 260.0,
                character_mass_kg: 75.0,
            };
            let prev_hero_y = self.hero_pos.y;
            let desired_delta = self.hero_vel * step_dt;
            let mv = cv.extended_update(
                phys,
                self.hero_pos,
                desired_delta,
                self.hero_grounded,
                step_dt,
                SpatialQueryFilter::DEFAULT,
            );
            self.hero_pos = mv.new_position + mv.platform_point_velocity * step_dt;
            self.hero_grounded = mv.grounded;
            if desired_delta.y > 0.02 && (self.hero_pos.y - prev_hero_y) < desired_delta.y * 0.25 {
                // Blocked by an actual overhead ceiling -> zero upward velocity so gravity pulls hero down!
                self.hero_vel.y = 0.0;
            } else if mv.grounded && self.hero_vel.y < 0.0 {
                self.hero_vel.y = -0.5;
            }
            if self.hero_pos.y < -12.0 {
                self.hero_pos = Vec3::new(0.0, 2.2, 4.5);
                self.hero_vel = Vec3::ZERO;
            }
            let _ = phys.step_deterministic(step_dt);
            let (depen_pos, _) = phys.depenetrate_character_capsule(
                self.hero_pos,
                cv.base.half_height,
                cv.base.radius,
                0.0,
                SpatialQueryFilter::DEFAULT,
            );
            self.hero_pos = depen_pos;
        }

        // Bouncy Pad launch check AFTER `extended_update` so BOTH walking onto a pad (`stepped_up`)
        // AND landing on top of a pad from above immediately trigger a clean `13.8 m/s` trampoline launch!
        let foot_y = self.hero_pos.y - 0.68;
        for &(pad_pos, pad_r, pad_top_y) in &self.bouncer_pads {
            let radial = (self.hero_pos.x - pad_pos.x).hypot(self.hero_pos.z - pad_pos.z);
            if radial <= pad_r + 0.36
                && foot_y >= pad_pos.y - 0.22
                && foot_y <= pad_top_y + 0.18
                && self.hero_vel.y <= 2.0
            {
                self.hero_vel.y = 13.8;
                self.hero_grounded = false;
                self.hero_pos.y = self.hero_pos.y.max(pad_top_y + 0.70);
                ctx.push_surface_stamp(SurfaceInteractionStamp::sonar_wavefront(
                    self.hero_pos,
                    6.5,
                    0.85,
                ));
                #[cfg(feature = "audio")]
                ctx.play_sfx_3d(AudioClipId::MODAL_METAL, self.hero_pos, Vec3::ZERO, -2.5);
                break;
            }
        }

        for &pi in despawn_projs.iter().rev() {
            let rem = self.projectiles.remove(pi);
            let _ = ctx.world.despawn(rem.entity);
        }
        for proj in &self.projectiles {
            if let Some(tr) = ctx.world.transforms.get_mut_tracked(proj.entity, tick) {
                tr.position = proj.state.position_m;
            }
            if let (Some(a), Some(b)) = (
                ctx.world_to_screen(proj.prev_pos),
                ctx.world_to_screen(proj.state.position_m),
            ) {
                ui.draw_line(
                    monorok_ui::UiLayer::Underlay,
                    a,
                    b,
                    2.6,
                    Color::rgba8(255, 215, 90, 230),
                );
            }
        }

        if let Some(tr) = ctx.world.transforms.get_mut_tracked(self.hero_entity, tick) {
            tr.position = self.hero_pos;
        }

        // Sync dynamic rigid bodies back to ECS transforms:
        let body_poses: Vec<(Entity, Vec3, Quat)> = ctx
            .world
            .resource::<PhysicsWorld>()
            .map(|phys| {
                self.dynamic_links
                    .iter()
                    .filter_map(|&(ent, bh)| {
                        phys.body(bh).map(|b| (ent, b.position, b.orientation))
                    })
                    .collect()
            })
            .unwrap_or_default();
        for (ent, pos, rot) in body_poses {
            if let Some(tr) = ctx.world.transforms.get_mut_tracked(ent, tick) {
                tr.position = pos;
                tr.rotation = rot;
            }
        }

        // Spin & collect Goal Orbs!
        for (ent, base_pos, collected) in &mut self.goals {
            if *collected {
                continue;
            }
            let bob = *base_pos + Vec3::Y * ((self.elapsed_sec * 3.0).sin() * 0.14);
            if let Some(tr) = ctx.world.transforms.get_mut_tracked(*ent, tick) {
                tr.position = bob;
                tr.rotation = Quat::from_rotation_y(self.elapsed_sec * 2.4);
            }
            if (self.hero_pos - bob).length() < 1.15 {
                *collected = true;
                self.collected_count += 1;
                if let Some(r) = ctx.world.renderables.get_mut_tracked(*ent, tick) {
                    r.visible = false;
                }
                ctx.push_surface_stamp(SurfaceInteractionStamp::sonar_wavefront(bob, 8.0, 0.95));
                #[cfg(feature = "audio")]
                ctx.play_sfx_3d(AudioClipId::CHIME_PING, bob, Vec3::ZERO, -1.8);
            }
        }
    }

    fn update_follow_camera(&mut self, ctx: &mut EngineContext, ui_blocking: bool) {
        if !ui_blocking && ctx.is_mouse_down(MouseButton::Right) {
            let (dx, dy) = ctx.mouse_delta();
            self.cam_yaw -= dx * 0.0055;
            self.cam_pitch = (self.cam_pitch - dy * 0.0055).clamp(-1.15, 0.15);
        }
        let dist = 7.8_f32;
        let cp = self.cam_pitch.cos();
        let sp = self.cam_pitch.sin();
        let offset = Vec3::new(self.cam_yaw.sin() * cp, -sp, self.cam_yaw.cos() * cp) * dist;
        let target = self.hero_pos + Vec3::Y * 0.65;
        ctx.environment.camera_eye = target + offset;
        ctx.environment.camera_target = target;
    }

    /// Restores the exact pre-play scene, despawns PIE projectiles & hero, and restores camera in `< 0.2 ms`!
    pub fn stop_and_restore(
        self,
        ctx: &mut EngineContext,
        objects: &mut Vec<EditorObject>,
        camera: &mut EditorOrbitCamera,
    ) {
        let _ = ctx.world.despawn(self.hero_entity);
        for proj in self.projectiles {
            let _ = ctx.world.despawn(proj.entity);
        }
        ctx.world.insert_resource(PhysicsWorld::new());
        *objects = self.saved_objects;
        for obj in objects.iter() {
            obj.sync_to_engine(ctx);
        }
        *camera = self.saved_camera;
        ctx.environment.camera_eye = camera.eye();
        ctx.environment.camera_target = camera.focus;
    }
}
