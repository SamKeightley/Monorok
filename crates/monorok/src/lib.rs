#![forbid(unsafe_code)]
//! `monorok`: Friendly public facade for the Monorok Engine (`SPEC.md API-001`..`API-006`, `GEN-006`).
//!
//! Every subsystem is compile-time feature-gated (`GEN-006`), while every lower layer remains
//! publicly accessible (`DESIGN.md` Principle 1: *Layers with escape hatches*).
//!
//! # 12-Line Minimal Playable Game (`API-001`)
//! ```rust
//! use monorok::prelude::*;
//!
//! struct CubeGame { cube: Entity }
//! impl Game for CubeGame {
//!     fn setup(ctx: &mut EngineContext) -> Self {
//!         Self { cube: ctx.spawn_lit_mesh(Vec3::new(0.0, 1.0, -5.0), 1) }
//!     }
//!     fn fixed_update(&mut self, ctx: &mut EngineContext, dt: f32) {
//!         ctx.translate(self.cube, Vec3::new(ctx.axis(ActionId(1)) * 4.0 * dt, 0.0, 0.0));
//!     }
//! }
//! let summary = Engine::default().run_headless::<CubeGame>(10);
//! assert_eq!(summary.fixed_ticks_run, 10);
//! ```

pub mod plugins;

pub use monorok_core as core;
pub use monorok_ecs as ecs;
pub use monorok_input as input;
pub use monorok_platform as platform;
pub use monorok_scene as scene;
pub use plugins::{AppBuilder, AppState, Plugin, RunIfInState, State, StateMachine};

#[cfg(feature = "animation")]
pub use monorok_anim as anim;
#[cfg(feature = "assets")]
pub use monorok_assets as assets;
#[cfg(feature = "audio")]
pub use monorok_audio as audio;
#[cfg(feature = "physics")]
pub use monorok_jolt as physics;
#[cfg(feature = "render")]
pub use monorok_render as render;
#[cfg(feature = "replay")]
pub use monorok_replay as replay;
#[cfg(feature = "render")]
pub use monorok_rhi as rhi;
#[cfg(feature = "backend-dx12")]
pub use monorok_rhi_dx12 as rhi_dx12;
#[cfg(feature = "backend-metal")]
pub use monorok_rhi_metal as rhi_metal;
#[cfg(feature = "backend-vulkan")]
pub use monorok_rhi_vk as rhi_vulkan;
#[cfg(feature = "scripting")]
pub use monorok_script as script;
#[cfg(feature = "shaders")]
pub use monorok_shader as shader;
#[cfg(feature = "ui")]
pub use monorok_ui as ui;

use monorok_core::{FixedClock, Vec3};
use monorok_ecs::{
    CapturePreviousTransformSystem, DeterministicSchedule, Entity, PhysicsIntegrationSystem,
    RenderCullAndSortSystem, Renderable, Transform, World,
};
use monorok_input::{
    ActionId, ActionKind, ActionMap, DeterministicInputFrame, InputSource, KeyCode, RawInputState,
};
use monorok_platform::{
    AudioStreamConfig, DesktopPlatform, DirectoryWatcher, HardwareClock, WatchedFileKind,
    Win32Window, WindowConfig,
};

/// Ergonomic single-import prelude without lifetime juggling (`API-003`).
pub mod prelude {
    pub use crate::{
        AppBuilder, AppState, Engine, EngineContext, EngineRunSummary, Game, Plugin, RunIfInState,
        State, StateMachine,
    };
    pub use monorok_core::{FixedClock, Handle, Mat4, Quat, StableId, Vec2, Vec3, Vec4};
    pub use monorok_ecs::{
        ArchetypeFilter, ArchetypeMask, Entity, Event, Events, Renderable, Resource, RigidBodyMode,
        ScheduleStage, Transform, Velocity, World,
    };
    pub use monorok_input::{ActionId, ActionKind, ActionMap, InputSource, KeyCode, MouseButton};
    #[cfg(feature = "physics")]
    pub use monorok_jolt::{
        ColliderShape, CollisionEvent, CollisionLayers, JointConstraint, LockedAxes,
        PhysicsSyncBridge, Sensor, SpatialQueryFilter,
    };
    pub use monorok_scene::{Prefab, Scene, SceneId, SceneManager};
}

/// Default sunlight & camera environment applied automatically (`API-004`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SceneEnvironment {
    pub sun_direction: Vec3,
    pub sun_illuminance_lux: f32,
    pub camera_eye: Vec3,
    pub camera_target: Vec3,
}

impl Default for SceneEnvironment {
    fn default() -> Self {
        Self {
            sun_direction: Vec3::new(-0.4, -0.8, -0.4).normalize_or_zero(),
            sun_illuminance_lux: 100_000.0,
            camera_eye: Vec3::new(0.0, 2.0, 5.0),
            camera_target: Vec3::ZERO,
        }
    }
}

/// Borrow-free gameplay context passed to [`Game`] callbacks (`API-002`, `API-003`).
///
/// Built directly atop [`monorok_ecs::World`] and [`monorok_input::ActionMap`], both of which
/// remain accessible via `ctx.world` and `ctx.actions` when dropping down a layer.
#[derive(Debug)]
pub struct EngineContext {
    pub world: World,
    pub actions: ActionMap,
    pub environment: SceneEnvironment,
    current_input: DeterministicInputFrame,
}

impl Default for EngineContext {
    fn default() -> Self {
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
            actions,
            environment: SceneEnvironment::default(),
            current_input,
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
        let mesh = monorok_assets::extract_glb_mesh(glb_bytes)?;
        let clusters = monorok_assets::build_meshlets(&mesh.positions, &mesh.indices)?;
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
}

/// High-level gameplay trait following the fixed `API-006` frame schedule.
pub trait Game: Sized {
    fn setup(ctx: &mut EngineContext) -> Self;
    fn fixed_update(&mut self, _ctx: &mut EngineContext, _fixed_dt: f32) {}
    fn update(&mut self, _ctx: &mut EngineContext, _frame_dt: f32) {}
    fn late_update(&mut self, _ctx: &mut EngineContext, _frame_dt: f32) {}
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EngineRunSummary {
    pub frames_rendered: u64,
    pub fixed_ticks_run: u64,
    pub extracted_instances: usize,
    pub world_state_hash: u64,
}

/// Top-level Monorok application runner executing the documented `API-006` frame schedule:
/// `Input -> FixedUpdate -> Update -> LateUpdate -> RenderExtract -> Render`.
#[derive(Clone, Debug)]
pub struct Engine {
    pub window: WindowConfig,
    pub fixed_dt_nanos: u64,
}

impl Default for Engine {
    fn default() -> Self {
        Self {
            window: WindowConfig::default(),
            fixed_dt_nanos: FixedClock::HZ_60_NANOS,
        }
    }
}

impl Engine {
    #[must_use]
    pub fn with_title(mut self, title: impl Into<String>) -> Self {
        self.window.title = title.into();
        self
    }

    /// Runs `frames` deterministic frames through the full `API-006` frame schedule.
    #[must_use]
    pub fn run_headless<G: Game>(&self, frames: u64) -> EngineRunSummary {
        let mut clock = FixedClock::new(self.fixed_dt_nanos);
        let mut platform = DesktopPlatform::new(self.window.clone(), AudioStreamConfig::default());
        let mut raw_input = RawInputState::new();
        let mut ctx = EngineContext::default();

        let mut core_schedule = DeterministicSchedule::new();
        core_schedule
            .add_system(CapturePreviousTransformSystem)
            .add_system(PhysicsIntegrationSystem)
            .add_system(RenderCullAndSortSystem::default());

        #[cfg(feature = "render")]
        let mut extract_packet = monorok_render::RenderExtractPacket::default();

        let mut game = G::setup(&mut ctx);
        let fixed_dt = clock.dt_seconds();
        let mut fixed_ticks_run = 0u64;

        for frame_idx in 0..frames {
            // 1. Input stage (`API-006`).
            platform.poll_os_input(&mut raw_input, frame_idx);
            ctx.current_input = ctx.actions.sample_frame_stateful(&raw_input, frame_idx);

            // 2. FixedUpdate stage (`API-006`).
            let steps = clock.accumulate(self.fixed_dt_nanos, 4);
            for _ in 0..steps {
                game.fixed_update(&mut ctx, fixed_dt);
                core_schedule.step(&mut ctx.world, fixed_dt);
                fixed_ticks_run += 1;
            }

            // 3. Variable-rate Update & LateUpdate stages (`API-006`).
            game.update(&mut ctx, fixed_dt);
            game.late_update(&mut ctx, fixed_dt);

            // 4. RenderExtract stage with sub-tick `alpha` interpolation (`API-006`, `PHY-003`).
            #[cfg(feature = "render")]
            extract_packet.extract_from_world(&ctx.world, clock.alpha());
        }

        #[cfg(feature = "render")]
        let extracted_instances = extract_packet.instances.len();
        #[cfg(not(feature = "render"))]
        let extracted_instances = ctx.world.renderables.len();

        EngineRunSummary {
            frames_rendered: frames,
            fixed_ticks_run,
            extracted_instances,
            world_state_hash: ctx.world.state_hash(),
        }
    }

    /// Opens a real OS desktop window (`Win32Window`), attaches a live Vulkan 1.3 swapchain and
    /// WASAPI shared-mode audio stream (`AUD-005`), and renders the 3D `World` + `AgX` sky + HUD
    /// interactively until closed or `max_frames` is reached (`PLAT-001`, `GPU-001`).
    ///
    /// Pass `visible = false` with `Some(n)` frames for off-screen automated integration tests.
    ///
    /// # Errors
    /// Returns an actionable error string if OS window creation fails.
    #[allow(clippy::too_many_lines)]
    pub fn run_windowed<G: Game>(
        &self,
        visible: bool,
        max_frames: Option<u64>,
    ) -> Result<EngineRunSummary, String> {
        let mut window = Win32Window::create(&self.window, visible)?;
        let audio_ring =
            std::sync::Arc::new(monorok_platform::SpscSampleRing::with_power_of_two_capacity(4096));
        let _wasapi = monorok_platform::WasapiAudioStream::start(
            AudioStreamConfig::default(),
            audio_ring,
            !visible,
        );
        let hw_clock = HardwareClock::new();
        let mut last_nanos = hw_clock.elapsed_nanos();
        let mut clock = FixedClock::new(self.fixed_dt_nanos);
        let mut raw_input = RawInputState::new();
        let mut ctx = EngineContext::default();

        let mut core_schedule = DeterministicSchedule::new();
        core_schedule
            .add_system(CapturePreviousTransformSystem)
            .add_system(PhysicsIntegrationSystem)
            .add_system(RenderCullAndSortSystem::default());

        #[cfg(feature = "backend-vulkan")]
        let mut vk_gpu = {
            let mut dev = monorok_rhi_vk::Vulkan13Device::new_hardware_or_headless(false);
            let (w, h) = window.client_size();
            let _ = dev.attach_surface(&monorok_rhi::SurfaceDesc {
                hinstance: window.hinstance(),
                hwnd: window.hwnd(),
                width: w,
                height: h,
                vsync: true,
                hdr_scrgb: self.window.hdr_scrgb,
            });
            dev
        };

        #[cfg(feature = "render")]
        let mut extract_packet = monorok_render::RenderExtractPacket::default();

        let mut game = G::setup(&mut ctx);
        let fixed_dt = clock.dt_seconds();
        let mut frames_rendered = 0u64;
        let mut fixed_ticks_run = 0u64;

        while window.pump_messages(&mut raw_input) {
            if max_frames.is_some_and(|limit| frames_rendered >= limit) {
                break;
            }
            let now_nanos = hw_clock.elapsed_nanos();
            let frame_nanos = if visible {
                now_nanos.saturating_sub(last_nanos).max(1_000_000)
            } else {
                self.fixed_dt_nanos
            };
            last_nanos = now_nanos;
            let frame_dt = (frame_nanos as f32) / 1_000_000_000.0;

            ctx.current_input = ctx
                .actions
                .sample_frame_stateful(&raw_input, frames_rendered);

            let steps = clock.accumulate(frame_nanos, 4);
            for _ in 0..steps {
                game.fixed_update(&mut ctx, fixed_dt);
                core_schedule.step(&mut ctx.world, fixed_dt);
                fixed_ticks_run += 1;
            }

            game.update(&mut ctx, frame_dt);
            game.late_update(&mut ctx, frame_dt);

            #[cfg(feature = "render")]
            extract_packet.extract_from_world(&ctx.world, clock.alpha());

            #[cfg(feature = "backend-vulkan")]
            {
                let view = monorok_render::PresenterViewDesc {
                    width: 320,
                    height: 180,
                    camera_eye: ctx.environment.camera_eye,
                    camera_target: ctx.environment.camera_target,
                    sun_direction: ctx.environment.sun_direction,
                    selected_entity: None,
                };
                let hud = [monorok_render::UiOverlayQuad {
                    x: 8,
                    y: 8,
                    width: 210,
                    height: 20,
                    fill_rgba: [18, 24, 34, 210],
                    border_rgba: [70, 140, 220, 255],
                    label: format!("MONOROK V1.0 TICK:{fixed_ticks_run}"),
                }];
                let rgba = monorok_render::render_world_rgba8_frame(&ctx.world, &view, &hud);
                let _ = vk_gpu.present_rgba8_frame(view.width, view.height, &rgba);
            }

            frames_rendered += 1;
        }

        #[cfg(feature = "render")]
        let extracted_instances = extract_packet.instances.len();
        #[cfg(not(feature = "render"))]
        let extracted_instances = ctx.world.renderables.len();

        Ok(EngineRunSummary {
            frames_rendered,
            fixed_ticks_run,
            extracted_instances,
            world_state_hash: ctx.world.state_hash(),
        })
    }
}

/// Telemetry returned by [`HotReloadCoordinator::poll_and_apply`] (`BUD-006`, `BUD-007`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HotReloadStepReport {
    pub scripts_reloaded: u32,
    pub shaders_recompiled: u32,
    pub assets_flagged: u32,
    pub elapsed_micros: u64,
}

/// Watches a project directory and applies live `.luau` script, `.slang` shader, and `.mrk`
/// asset hot reloads while the engine is running (`BUD-006 <= 100 ms`, `BUD-007 <= 500 ms`).
#[derive(Debug)]
pub struct HotReloadCoordinator {
    watcher: DirectoryWatcher,
    clock: HardwareClock,
}

impl HotReloadCoordinator {
    #[must_use]
    pub fn watch(project_dir: impl Into<std::path::PathBuf>) -> Self {
        Self {
            watcher: DirectoryWatcher::watch(project_dir),
            clock: HardwareClock::new(),
        }
    }

    /// Polls pending filesystem events and applies live script reloads (`SCR-005`) and shader
    /// recompilations (`SHD-003`).
    pub fn poll_and_apply(
        &self,
        #[cfg(feature = "scripting")] mut luau_vm: Option<&mut monorok_script::LuauVm>,
        #[cfg(feature = "shaders")] mut slang: Option<&mut monorok_shader::SlangCompiler>,
        world: &mut World,
        input: &DeterministicInputFrame,
    ) -> HotReloadStepReport {
        let _ = (&world, input);
        let events = self.watcher.drain_events();
        if events.is_empty() {
            return HotReloadStepReport::default();
        }
        let start = self.clock.elapsed_nanos();
        let mut report = HotReloadStepReport::default();

        for ev in events {
            match ev.kind {
                WatchedFileKind::LuauScript =>
                {
                    #[cfg(feature = "scripting")]
                    if let Some(vm) = luau_vm.as_deref_mut() {
                        if let Ok(src) = std::fs::read_to_string(&ev.full_path) {
                            if vm
                                .load_or_reload(&ev.relative_path, &src, world, input)
                                .is_ok()
                            {
                                report.scripts_reloaded += 1;
                            }
                        }
                    }
                }
                WatchedFileKind::SlangShader =>
                {
                    #[cfg(feature = "shaders")]
                    if let Some(compiler) = slang.as_deref_mut() {
                        if compiler.is_available() && !ev.relative_path.ends_with("common.slang") {
                            let entry = if ev.relative_path.contains("cull") {
                                "csCullMeshlets"
                            } else {
                                "csShadePbr"
                            };
                            if compiler
                                .compile_file(
                                    &ev.full_path,
                                    ev.full_path.parent(),
                                    entry,
                                    monorok_shader::ShaderStage::Compute,
                                    monorok_shader::ShaderTarget::Spirv1_5,
                                )
                                .is_ok()
                            {
                                report.shaders_recompiled += 1;
                            }
                        }
                    }
                }
                WatchedFileKind::TextScene
                | WatchedFileKind::GlbMesh
                | WatchedFileKind::PngTexture
                | WatchedFileKind::WavAudio => {
                    report.assets_flagged += 1;
                }
                WatchedFileKind::Other => {}
            }
        }
        report.elapsed_micros = (self.clock.elapsed_nanos() - start) / 1_000;
        report
    }
}

#[cfg(test)]
mod tests {
    use super::prelude::*;
    use super::*;

    struct TestHotGame;
    impl Game for TestHotGame {
        fn setup(ctx: &mut EngineContext) -> Self {
            let _ = ctx.spawn_lit_mesh(Vec3::new(0.0, 1.0, -3.0), 1);
            Self
        }
    }

    #[test]
    fn engine_runs_offscreen_windowed_frames_and_hot_reloads_luau_script() {
        let summary = Engine::default()
            .with_title("Monorok Windowed Integration")
            .run_windowed::<TestHotGame>(false, Some(2))
            .unwrap();
        assert_eq!(summary.frames_rendered, 2);
        assert_eq!(summary.extracted_instances, 1);

        #[cfg(all(feature = "scripting", feature = "shaders"))]
        {
            let temp = std::env::temp_dir().join("monorok_hot_reload_test");
            let _ = std::fs::remove_dir_all(&temp);
            std::fs::create_dir_all(&temp).unwrap();
            let script_path = temp.join("live.luau");
            std::fs::write(
                &script_path,
                "function on_setup() state.h = world.spawn(vec3(0.0, 0.0, 0.0)) end\n\
                 function step() world.translate(state.h, vec3(1.0, 0.0, 0.0)) end",
            )
            .unwrap();

            let mut ctx = EngineContext::default();
            let mut vm = monorok_script::LuauVm::new(monorok_script::SandboxPolicy::default());
            let initial_src = std::fs::read_to_string(&script_path).unwrap();
            vm.load_or_reload(
                "live.luau",
                &initial_src,
                &mut ctx.world,
                &ctx.current_input,
            )
            .unwrap();
            vm.call("on_setup", &[], &mut ctx.world, &ctx.current_input)
                .unwrap();

            let coordinator = HotReloadCoordinator::watch(&temp);
            // Modify script on disk while preserving `state.h` (`SCR-005`, `BUD-006 <= 100 ms`).
            std::fs::write(
                &script_path,
                "function step() world.translate(state.h, vec3(5.0, 0.0, 0.0)) end",
            )
            .unwrap();

            let mut reloaded = false;
            for _ in 0..30 {
                let rep = coordinator.poll_and_apply(
                    Some(&mut vm),
                    None,
                    &mut ctx.world,
                    &ctx.current_input,
                );
                if rep.scripts_reloaded > 0 {
                    assert!(rep.elapsed_micros < 100_000); // BUD-006 <= 100 ms
                    reloaded = true;
                    break;
                }
                std::thread::sleep(std::time::Duration::from_millis(15));
            }
            assert!(reloaded);
            vm.call("step", &[], &mut ctx.world, &ctx.current_input)
                .unwrap();
            let ent = ctx.world.entities().next().unwrap();
            assert!((ctx.position(ent).x - 5.0).abs() < 1e-4);
            drop(coordinator);
            let _ = std::fs::remove_dir_all(&temp);
        }
    }

    #[test]
    fn bevy_plugin_state_machine_and_glb_bundle_spawning_work() {
        // Verify Bevy-parity Plugin + StateMachine + OnEnter/OnExit + RunIfInState (`ENT-009`).
        #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
        enum FlowState {
            Menu,
            Playing,
        }
        #[derive(Debug, PartialEq)]
        struct Score(u32);
        struct ScoreSystem;
        impl monorok_ecs::DeterministicSystem for ScoreSystem {
            fn name(&self) -> &'static str {
                "ScoreSystem"
            }
            fn run(&mut self, world: &mut World, _dt: f32) {
                if let Some(s) = world.resource_mut::<Score>() {
                    s.0 += 10;
                }
            }
        }
        struct CombatPlugin;
        impl Plugin for CombatPlugin {
            fn build(&self, app: &mut AppBuilder) {
                app.insert_resource(Score(0))
                    .init_state(FlowState::Menu)
                    .add_system_in_state(
                        ScheduleStage::FixedUpdate,
                        FlowState::Playing,
                        ScoreSystem,
                    );
            }
        }

        let mut app = AppBuilder::new();
        app.add_plugin(&CombatPlugin);
        app.step_frame(1.0 / 60.0);
        assert_eq!(app.world.resource::<Score>(), Some(&Score(0)));

        let mut sm = StateMachine::new();
        sm.add_on_enter(FlowState::Playing, |w| {
            if let Some(s) = w.resource_mut::<Score>() {
                s.0 += 100;
            }
        });
        app.world
            .resource_mut::<State<FlowState>>()
            .unwrap()
            .set_next(FlowState::Playing);
        assert!(sm.apply_transitions(&mut app.world));
        app.step_frame(1.0 / 60.0);
        assert_eq!(app.world.resource::<Score>(), Some(&Score(110)));

        #[cfg(feature = "assets")]
        {
            let glb = monorok_assets::encode_glb_mesh(&monorok_assets::ExtractedGlbMesh {
                positions: vec![
                    Vec3::new(0.0, 0.0, 0.0),
                    Vec3::new(1.0, 0.0, 0.0),
                    Vec3::new(0.0, 1.0, 0.0),
                ],
                normals: vec![Vec3::Z, Vec3::Z, Vec3::Z],
                uvs: vec![Vec2::ZERO, Vec2::new(1.0, 0.0), Vec2::new(0.0, 1.0)],
                joint_indices: Vec::new(),
                joint_weights: Vec::new(),
                indices: vec![0, 1, 2],
            });
            let mut ctx = EngineContext::default();
            let mut scene = Scene::new(SceneId(1), "Level", "level.mrk");
            let spawned = ctx
                .spawn_glb_bundle(
                    &glb,
                    "PropTriangle",
                    Transform::from_xyz(3.0, 2.0, -4.0),
                    7,
                    Some(&mut scene),
                )
                .unwrap();
            assert_eq!(spawned.meshlet_count, 1);
            assert_eq!(spawned.triangle_count, 1);
            assert_eq!(spawned.scene_node_id, Some(1));
            assert!((ctx.position(spawned.entity).x - 3.0).abs() < 1e-5);
        }
    }
}
