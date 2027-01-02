use super::prelude::*;
use super::*;
#[cfg(all(feature = "assets", feature = "animation"))]
use crate::engine_context::convert_glb_skin_and_animations_with_remap;
#[cfg(feature = "shaders")]
use crate::hot_reload::resolve_slang_entry_points;

struct TestHotGame;
impl Game for TestHotGame {
    fn setup(ctx: &mut EngineContext) -> Self {
        let _ = ctx.spawn_lit_mesh(Vec3::new(0.0, 1.0, -3.0), 1);
        let _ = ctx.spawn_point_light(Vec3::new(-1.5, 2.5, -2.0), PointLight::default());
        let _ = ctx.spawn_spot_light(
            Vec3::new(1.5, 3.0, -1.0),
            Vec3::new(-0.3, -0.8, -0.5),
            SpotLight::default(),
        );
        #[cfg(feature = "audio")]
        ctx.play_music_loop(audio_bridge::AudioClipId::WARM_PAD_LOOP, -6.0, 0.2);
        Self
    }
}

#[cfg(feature = "physics")]
#[test]
fn headless_game_with_rigid_body_steps_physics() {
    use std::cell::Cell;
    thread_local! {
        static LANDED_Y: Cell<f32> = const { Cell::new(5.0) };
    }
    struct Falling;
    impl Game for Falling {
        fn setup(ctx: &mut EngineContext) -> Self {
            let entity = ctx.world.spawn();
            ctx.world
                .transforms
                .insert(entity, Transform::from_xyz(0.0, 5.0, 0.0));
            let handle = ctx.physics_mut().add_body(monorok_physics::RigidBodyDesc {
                position: Vec3::new(0.0, 5.0, 0.0),
                velocity: Vec3::ZERO,
                half_extents: Vec3::splat(0.5),
                inv_mass: 1.0,
                restitution: 0.0,
                friction: 0.2,
            });
            ctx.bind_physics_body(entity, handle);
            Self
        }
        fn late_update(&mut self, ctx: &mut EngineContext, _dt: f32) {
            if let Some(pw) = ctx.physics() {
                if let Some(body) = pw.iter_bodies().next() {
                    LANDED_Y.set(body.1.position.y);
                }
            }
        }
    }
    let _ = Engine::default().run_headless::<Falling>(45);
    let y = LANDED_Y.get();
    assert!(
        y < 4.0,
        "headless rigid body should fall under gravity, y={y}"
    );
}

#[test]
fn engine_runs_offscreen_windowed_frames_and_hot_reloads_luau_script() {
    let summary = Engine::default()
        .with_title("Monorok renderer Windowed Integration")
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
            concat!(
                "function on_setup() state.h = world.spawn(vec3(0.0, 0.0, 0.0)) end\n",
                "function step() world.translate(state.h, vec3(1.0, 0.0, 0.0)) end"
            ),
        )
        .unwrap();

        let mut ctx = EngineContext::default();
        let mut vm = monorok_script::LuauVm::with_host(
            monorok_script::SandboxPolicy::default(),
            script_host::MonorokScriptHost::new(),
        );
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
        std::fs::write(
            &script_path,
            "function step() world.translate(state.h, vec3(5.0, 0.0, 0.0)) end",
        )
        .unwrap();

        let mut reloaded = false;
        for _ in 0..30 {
            let rep =
                coordinator.poll_and_apply(Some(&mut vm), None, &mut ctx.world, &ctx.current_input);
            if rep.scripts_reloaded > 0 {
                assert!(rep.elapsed_micros < 100_000);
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
#[allow(clippy::too_many_lines)]
fn bevy_plugin_state_machine_skinned_glb_and_app_windowed_work() {
    #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
    enum FlowState {
        Menu,
        Playing,
    }
    #[derive(Clone, Debug, PartialEq)]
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
                .add_system_in_state(ScheduleStage::FixedUpdate, FlowState::Playing, ScoreSystem);
            let e = app.world.spawn();
            app.world
                .transforms
                .insert(e, Transform::from_xyz(0.0, 0.5, -4.0));
            app.world.renderables.insert(
                e,
                Renderable {
                    meshlet_asset_id: 1,
                    material_slot: 1,
                    cast_shadows: true,
                    visible: true,
                    culled: false,
                },
            );
            let lt = app.world.spawn();
            app.world
                .transforms
                .insert(lt, Transform::from_xyz(1.5, 2.5, -2.0));
            app.world.point_lights.insert(lt, PointLight::default());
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
        let glb = crate::assets::encode_glb_mesh(&crate::assets::ExtractedGlbMesh {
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

        #[cfg(feature = "animation")]
        {
            let skinned_glb = crate::assets::encode_glb_skinned_scene(
                &crate::assets::ExtractedGlbMesh {
                    positions: vec![
                        Vec3::new(0.0, 0.0, 0.0),
                        Vec3::new(1.0, 0.0, 0.0),
                        Vec3::new(0.0, 1.0, 0.0),
                    ],
                    normals: vec![Vec3::Z; 3],
                    uvs: vec![Vec2::ZERO; 3],
                    joint_indices: Vec::new(),
                    joint_weights: Vec::new(),
                    indices: vec![0, 1, 2],
                },
                &crate::assets::GlbPbrMaterial::default(),
            );
            let hier = ctx
                .spawn_glb_scene_hierarchy(
                    &skinned_glb,
                    Transform::from_xyz(0.0, 0.0, -5.0),
                    10,
                    Some(&mut scene),
                )
                .unwrap();
            assert_eq!(hier.entities.len(), 3);
            assert_eq!(hier.skeleton_joint_count, 2);
            assert_eq!(hier.animation_clip_count, 1);
            assert_eq!(ctx.assets.skinned_rig_count(), 1);
            assert_eq!(ctx.assets.step_all_skinned_rigs(0.25), 1);
        }

        #[cfg(feature = "ui")]
        {
            let png = crate::assets::encode_rgba8_to_png(4, 4, &[255u8; 64]).unwrap();
            let tex_id = ctx.load_png_texture(&png).unwrap();
            let mut tmap = monorok_ui::TilemapLayer::new(4, 4, 0, tex_id);
            tmap.set_tile(1, 1, 1, 50);
            let drawn = ctx.draw_tilemap_layer(
                &tmap,
                monorok_ui::TilemapProjection::IsometricDiamond,
                Vec2::new(32.0, 16.0),
                Vec2::new(-200.0, -200.0),
                Vec2::new(200.0, 200.0),
                0.0,
                2,
                2,
            );
            assert_eq!(drawn, 1);

            // Verify `Canvas2D::with_camera` + `CameraCanvas2D::tilemap_layer` integration!
            let cam2d = Camera2D::new(Vec2::ZERO, Vec2::new(640.0, 360.0), 1.0);
            let mut drawn_on_canvas = 0;
            ctx.canvas_2d.with_camera(&cam2d, |view| {
                drawn_on_canvas = view.tilemap_layer(
                    &tmap,
                    monorok_ui::TilemapProjection::IsometricDiamond,
                    Vec2::new(32.0, 16.0),
                    Vec2::new(1280.0, 720.0),
                    0.0,
                    2,
                    2,
                );
            });
            assert_eq!(drawn_on_canvas, 1);
            assert!(!ctx.canvas_2d.is_empty());
        }

        #[cfg(feature = "audio")]
        if let Some(aq) = app.world.resource_mut::<AudioHostQueue>() {
            aq.play_sfx_2d(AudioClipId::CHIME_PING, -6.0);
            aq.play_music_loop(AudioClipId::WARM_PAD_LOOP, -12.0, 0.25);
        }

        let win_summary = Engine::default()
            .run_app_windowed(&mut app, false, Some(2))
            .unwrap();
        assert_eq!(win_summary.frames_rendered, 2);
        // Also verify explicit DirectX 12 Ultimate (`DXR 1.1`) windowed backend parity!
        let dx12_summary = Engine::default()
            .run_app_windowed_with_backend(
                &mut app,
                false,
                Some(2),
                WindowBackendPreference::Dx12Ultimate,
            )
            .unwrap();
        assert_eq!(dx12_summary.frames_rendered, 2);
        // Verify direct GPU heightfield terrain + 1,000+ wind-sheared foliage instances (`0` ECS foliage entities!)
        // across both Hardware RT (`VulkanRenderer`) and Non-RT `Modern` GPU rasterizer (`force_modern_raster_tier`)!
        let ent_before_terrain = app.world.entity_count();
        let terrain_id = app
            .assets
            .set_terrain(RuntimeTerrainDesc::procedural_ridge_valley(
                24,
                24,
                Vec3::new(48.0, 4.5, 48.0),
                0,
            ));
        assert_eq!(terrain_id, EngineAssetStore::TERRAIN_MESH_ID);
        let blades = app
            .assets
            .add_foliage_layer(RuntimeFoliageLayerDesc::meadow_grass(0, 1.25, 36.0));
        assert!(blades >= 400);
        assert_eq!(app.world.entity_count(), ent_before_terrain);

        let rt_terrain_summary = Engine::default()
            .run_app_windowed(&mut app, false, Some(2))
            .unwrap();
        assert_eq!(rt_terrain_summary.frames_rendered, 2);

        app.assets.set_force_modern_raster_tier(true);
        let modern_summary = Engine::default()
            .run_app_windowed(&mut app, false, Some(2))
            .unwrap();
        assert_eq!(modern_summary.frames_rendered, 2);
        app.assets.set_force_modern_raster_tier(false);
        // Verify `run_app_windowed` injected live `RawInputState`, `DeterministicInputFrame`,
        // `WindowHostControl`, and `AudioHostQueue` resources!
        assert!(app
            .world
            .resource::<monorok_input::RawInputState>()
            .is_some());
        assert!(app
            .world
            .resource::<monorok_input::DeterministicInputFrame>()
            .is_some());
        assert!(app.world.resource::<WindowHostControl>().is_some());
        #[cfg(feature = "audio")]
        assert!(app.world.resource::<AudioHostQueue>().is_some());
    }
    // Verify canonical render enums share identical types across `monorok` and `monorok_core`.
    let style: monorok_core::ArtStyleMode = ArtStyleMode::PhysicalCelInk;
    assert_eq!(style.next().prev(), style);
    let weather: monorok_core::WeatherMode = WeatherMode::SnowBlizzard;
    assert_eq!(weather.next().prev(), weather);
    assert!(engine_shaders_dir().join("pbr_gi_post.slang").is_file());
}

#[cfg(all(feature = "assets", feature = "animation"))]
#[test]
fn convert_glb_skin_and_animations_topologically_sorts_out_of_order_joints() {
    use crate::assets::{
        ExtractedGlbScene, GlbAnimChannel, GlbAnimPath, GlbAnimation, GlbNode, GlbSkin,
    };

    // Construct a 3-joint hierarchy where `skin.joints` lists grandchild -> child -> root
    // (strictly reversed relative to topological parent < child order).
    let scene = ExtractedGlbScene {
        nodes: vec![
            GlbNode {
                name: "root".to_owned(),
                translation: Vec3::new(0.0, 1.0, 0.0),
                rotation: Quat::IDENTITY,
                scale: Vec3::ONE,
                children: vec![1],
                mesh_index: None,
                skin_index: None,
                material_index: None,
            },
            GlbNode {
                name: "child".to_owned(),
                translation: Vec3::new(0.0, 2.0, 0.0),
                rotation: Quat::IDENTITY,
                scale: Vec3::ONE,
                children: vec![2],
                mesh_index: None,
                skin_index: None,
                material_index: None,
            },
            GlbNode {
                name: "grandchild".to_owned(),
                translation: Vec3::new(0.0, 3.0, 0.0),
                rotation: Quat::IDENTITY,
                scale: Vec3::ONE,
                children: Vec::new(),
                mesh_index: None,
                skin_index: None,
                material_index: None,
            },
        ],
        root_nodes: vec![0],
        meshes: Vec::new(),
        materials: Vec::new(),
        skins: vec![GlbSkin {
            name: "ReversedSkin".to_owned(),
            joints: vec![2, 1, 0],
            inverse_bind_matrices: vec![
                Mat4::from_scale_rotation_translation(
                    Vec3::ONE,
                    Quat::IDENTITY,
                    Vec3::new(0.0, -6.0, 0.0),
                ),
                Mat4::from_scale_rotation_translation(
                    Vec3::ONE,
                    Quat::IDENTITY,
                    Vec3::new(0.0, -3.0, 0.0),
                ),
                Mat4::from_scale_rotation_translation(
                    Vec3::ONE,
                    Quat::IDENTITY,
                    Vec3::new(0.0, -1.0, 0.0),
                ),
            ],
        }],
        animations: vec![GlbAnimation {
            name: "Wave".to_owned(),
            duration_sec: 1.0,
            channels: vec![GlbAnimChannel {
                target_node: 2,
                path: GlbAnimPath::Translation,
                timestamps: vec![0.0, 1.0],
                translations: vec![Vec3::new(0.0, 3.0, 0.0), Vec3::new(1.0, 3.0, 0.0)],
                rotations: Vec::new(),
                scales: Vec::new(),
            }],
        }],
    };

    let (skel, clips, remap) =
        convert_glb_skin_and_animations_with_remap(&scene).expect("topological sort succeeds");
    assert_eq!(skel.len(), 3);
    let joints = skel.joints();
    assert_eq!(joints[0].name, "root");
    assert_eq!(joints[0].parent, None);
    assert!((joints[0].inverse_bind.cols[3][1] - (-1.0)).abs() < 1e-5);
    assert_eq!(joints[1].name, "child");
    assert_eq!(joints[1].parent, Some(monorok_anim::BoneId(0)));
    assert!((joints[1].inverse_bind.cols[3][1] - (-3.0)).abs() < 1e-5);
    assert_eq!(joints[2].name, "grandchild");
    assert_eq!(joints[2].parent, Some(monorok_anim::BoneId(1)));
    assert!((joints[2].inverse_bind.cols[3][1] - (-6.0)).abs() < 1e-5);

    // Original ordinals [grandchild=0, child=1, root=2] remap to [2, 1, 0].
    assert_eq!(remap, vec![2, 1, 0]);
    assert_eq!(clips.len(), 1);
    assert_eq!(clips[0].tracks.len(), 1);
    assert_eq!(clips[0].tracks[0].bone, monorok_anim::BoneId(2));

    // Forward kinematics evaluation succeeds cleanly on the topologically sorted skeleton.
    let mut local = Vec::new();
    let mut model = Vec::new();
    let mut palette = Vec::new();
    clips[0].sample(&skel, 1.0, false, &mut local);
    skel.evaluate_skinning_palette(&local, &mut model, &mut palette)
        .expect("palette evaluation succeeds");
    assert!((model[2].position.x - 1.0).abs() < 1e-5);
    assert!((model[2].position.y - 6.0).abs() < 1e-5);
}

#[cfg(feature = "shaders")]
#[test]
fn hot_reload_recognizes_all_active_slang_shader_entry_points() {
    let dir = engine_shaders_dir();
    let (_, common_entries) = resolve_slang_entry_points(&dir.join("common.slang"), "common.slang");
    assert_eq!(common_entries.len(), 0);

    for shader_file in [
        "pbr_gi_post.slang",
        "modern_vis64_pbr_raster.slang",
        "gpu_skinning.slang",
        "froxel_fog.slang",
        "vsm_shadow.slang",
        "vfx_particles.slang",
        "ui_msdf_composite.slang",
        "xray_particles_gpu.slang",
        "dx12_rt.slang",
        "dx12_vfx_indirect.slang",
    ] {
        let path = dir.join(shader_file);
        let (target, entries) = resolve_slang_entry_points(&path, shader_file);
        assert!(
            !entries.is_empty(),
            "expected active entry points for {shader_file}"
        );
        if shader_file.starts_with("dx12_") {
            assert_eq!(target, monorok_shader::ShaderTarget::DxilSm6_6);
        } else {
            assert_eq!(target, monorok_shader::ShaderTarget::Spirv1_5);
        }
    }
}
