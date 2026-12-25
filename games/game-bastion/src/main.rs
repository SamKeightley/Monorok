#![forbid(unsafe_code)]
//! `game-bastion`: Reference vertical-slice desktop executable built in 100% Safe Rust
//! exercising the entire M0–M4 Monorok Engine stack: ECS, `.mrks` Scenes, `monorok-studio` PIE,
//! Input Buffering + Coyote Time, Jolt Physics + `CharacterController`, Spatial Audio, LZ4
//! `.mrkpak` Assets + BC7, Node `MaterialGraph` Slang Shaders, Two-Bone IK + Look-At Animation,
//! Accessible Flexbox UI + Closed Captions, Luau VM (`for` loops), `HighEnd` Meshlet DAG +
//! `ReSTIR` GI/DI + `BLAS`/`TLAS`, Vulkan 1.3 + DirectX 12 Ultimate HALs, and FNV-1a Replay.

use monorok::{
    ai::{
        compute_squad_formation_slots, CrowdSimulator, FlowField2D, FogOfWarGrid, NavMesh,
        NavMeshBuildConfig, SquadFormation,
    },
    engine_shaders_dir,
    net::{NetPacket, NetPayload, RollbackConfig, RollbackSession},
    AppBuilder, Engine, EngineContext, Game, Plugin, SceneEnvironment,
};
use monorok_anim::{
    solve_damped_look_at_quat, solve_fabrik_chain, solve_two_bone_ik_positions, AnimNotifyMarker,
    AnimStateMachine, AnimStateMotion, AnimStateNode, AnimTransition, AnimationClip, Skeleton,
    TransitionCondition,
};
use monorok_assets::texture_cook::cook_png_to_mipmapped_bc7_mrk;
use monorok_assets::{
    build_meshlets, pack_mrk_container, AssetKind, MrkPackArchive, MrkPackBuilder,
};
use monorok_audio::{
    compute_multi_ray_obstruction, evaluate_reverb_zones, spatialize_emitter_3d,
    synthesize_builtin_sfx_bank, AudioBus, AudioListener3d, ReverbZone3D, SpatialAudioGraph,
    SpatialAudioMixer, SpatialVoiceDesc, DEFAULT_SAMPLE_RATE,
};
use monorok_codecs::{
    compress_hdr_to_bc6h_uf16, decode_jpeg_to_rgba8, decode_ogg_audio, decode_radiance_hdr,
    encode_glb_skinned_scene, encode_ogg_adpcm, encode_radiance_hdr, encode_rgba8_to_jpeg,
    encode_rgba8_to_png, extract_glb_mesh, extract_glb_scene, pack_meshlet_set_binary,
    ExtractedGlbMesh, GlbPbrMaterial,
};
use monorok_core::{
    DeterministicRng, Fix32, FixVec2, FixedClock, Fnv64Hasher, Mat4, MemoryBudgetTracker, Quat,
    StableId, SubsystemTag, Vec2, Vec3, WorldPos64,
};
use monorok_ecs::{
    query_join_2, AcousticOcclusionSystem, AudioEmitter, CapturePreviousTransformSystem,
    DeterministicSchedule, Entity, PhysicsBody, PhysicsIntegrationSystem, PointLight,
    RenderCullAndSortSystem, Renderable, RigidBodyMode, SpotLight, Transform, Velocity, World,
};
use monorok_input::{
    ActionId, ActionKind, ActionMap, CoyoteTimer, GamepadAxis, InputBuffer, InputSource, KeyCode,
    MouseButton, RawInputState,
};
use monorok_physics::{
    compute_ballistic_lead_intercept, BodyHandle, CharacterController, CharacterVirtual,
    ColliderShape, CompoundSubShape, PhysicsSyncBridge, PhysicsWorld, Ragdoll, RigidBodyDesc,
    SpaceflightConfig6Dof, SpaceflightInput, SpaceflightState6Dof, VehicleConstraint,
    VehicleControlInput, VehicleDriveMode, WheelSettings,
};
use monorok_platform::{AudioStreamConfig, DesktopPlatform, WindowConfig};
use monorok_render::{
    adapt_exposure_ev100_temporal, build_3d_billboard_quad, build_camera_view_proj_matrix,
    select_8way_sprite_angle, AccelStructureManager, BillboardLockMode, ClipmapTerrain,
    ColorGradingLut3D, DiagnosticOverlay, FoliageScatterField, FrameGraph, FsrTemporalUpscaler,
    GpuPunctualLight, HiZPyramid, MeshletLodDag, OverlayTelemetry, ParticleEmitterDesc,
    PostProcessConfig, PostProcessSettings, PostProcessStack, RenderExtractPacket,
    RenderQualitySettings, RenderTier, RestirReservoir, RestirSample, ShProbe9, SvgfDenoiser,
    SvgfPixelSample, TemporalUpscaler, TlasInstance, UpscaleInput, VfxSimulation,
    VirtualShadowMapCache, VisibilityId64, VolumetricAtmosphereConfig, WorldRadianceCache,
};
use monorok_replay::ReplayLog;
use monorok_rhi::{GpuHeapSubAllocator, GraphicsDevice};
use monorok_rhi_dx12::Dx12Device;
use monorok_rhi_vk::Vulkan13Device;
use monorok_scene::{
    decode_scene_binary_payload, deserialize_scene_from_mrks, encode_scene_binary_payload, SceneId,
    SceneManager, WorldSectorStreamer,
};
use monorok_script::{
    with_csharp_host_context, CSharpHostBridge, CSharpNativeApiTable, FfiVec3, LuauValue, LuauVm,
    SandboxPolicy, ScriptTimerScheduler,
};
use monorok_shader::{MaterialAsset, MaterialGraph, MaterialNode};
use monorok_studio::{StudioEditor, StudioSubsystemSummary};
use monorok_ui::{
    build_default_msdf_atlas, build_ui_gpu_batches, shape_bidi_runs, AccessRole,
    AccessibilitySettings, CaptionQueue, ColorBlindMode, FontFallbackChain, SpriteBatcher,
    TextDirection, TilemapLayer, TilemapProjection, UiNodeId, UiStyle, UiTree,
};

pub mod showcase;

const BASTION_DIRECTOR_LUAU: &str = include_str!("../scripts/bastion_director.luau");
const CITADEL_SCENE_MRKS: &str = include_str!("../scenes/citadel.mrks");

const ACTION_MOVE_FORWARD: ActionId = ActionId(1);
const ACTION_STRAFE: ActionId = ActionId(2);
const ACTION_JUMP: ActionId = ActionId(3);
const ACTION_PRIMARY_STRIKE: ActionId = ActionId(4);

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BastionRunSummary {
    pub ticks_executed: u64,
    pub gpu_fence_value: u64,
    pub compiled_barriers: usize,
    pub aliased_vram_saved_bytes: u64,
    pub cooked_meshlets: usize,
    pub dag_lod_nodes: usize,
    pub a11y_ui_nodes: usize,
    pub sun_illuminance_lux: u32,
    pub final_combined_digest: u64,
    pub replay_session_digest: u64,
}

fn configure_action_map() -> ActionMap {
    let mut map = ActionMap::new();
    map.register_action(ACTION_MOVE_FORWARD, "MoveForward", ActionKind::Axis, 0.12);
    map.bind(ACTION_MOVE_FORWARD, InputSource::Key(KeyCode::KeyW), 1.0);
    map.bind(ACTION_MOVE_FORWARD, InputSource::Key(KeyCode::KeyS), -1.0);

    map.register_action(ACTION_STRAFE, "Strafe", ActionKind::Axis, 0.15);
    map.bind(ACTION_STRAFE, InputSource::Key(KeyCode::KeyD), 1.0);
    map.bind(ACTION_STRAFE, InputSource::Key(KeyCode::KeyA), -1.0);
    map.bind(
        ACTION_STRAFE,
        InputSource::GamepadAxis(GamepadAxis::LeftStickX),
        1.0,
    );

    map.register_action(ACTION_JUMP, "Jump", ActionKind::Digital, 0.10);
    map.bind(ACTION_JUMP, InputSource::Key(KeyCode::Space), 1.0);

    map.register_action(
        ACTION_PRIMARY_STRIKE,
        "PrimaryStrike",
        ActionKind::Digital,
        0.10,
    );
    map.bind(
        ACTION_PRIMARY_STRIKE,
        InputSource::MouseButton(MouseButton::Left),
        1.0,
    );
    map
}

struct BastionTelemetryPlugin;
impl Plugin for BastionTelemetryPlugin {
    fn build(&self, app: &mut AppBuilder) {
        app.add_system(
            monorok_ecs::ScheduleStage::FixedUpdate,
            PhysicsSyncBridge::default(),
        );
    }
}

#[allow(clippy::too_many_lines)]
fn cook_bastion_pak_materials_and_high_end_dag() -> (usize, usize) {
    let glb = encode_glb_skinned_scene(
        &ExtractedGlbMesh {
            positions: vec![
                Vec3::new(-0.5, 0.0, -0.5),
                Vec3::new(0.5, 0.0, -0.5),
                Vec3::new(0.5, 3.0, -0.5),
                Vec3::new(-0.5, 3.0, -0.5),
            ],
            normals: vec![Vec3::Z; 4],
            uvs: vec![Vec2::ZERO; 4],
            joint_indices: Vec::new(),
            joint_weights: Vec::new(),
            indices: vec![0, 1, 2, 0, 2, 3],
        },
        &GlbPbrMaterial::default(),
    );
    let _scene_glb = extract_glb_scene(&glb).expect("valid skinned animated .glb scene");
    let mesh = extract_glb_mesh(&glb).expect("valid procedural .glb mesh");
    let clusters = build_meshlets(&mesh.positions, &mesh.indices).expect("valid quad mesh");
    let pillar_id = StableId::from_path("meshes/bastion_pillar.glb");
    let mrk_bytes = pack_mrk_container(
        AssetKind::MeshletClusterSet,
        pillar_id,
        &pack_meshlet_set_binary(&clusters),
    );

    let basalt_png = encode_rgba8_to_png(4, 4, &[32u8; 4 * 4 * 4]).expect("valid 4x4 PNG");
    let tex_id = StableId::from_path("textures/obsidian_basalt.png");
    let (bc7_mrk, _mips) =
        cook_png_to_mipmapped_bc7_mrk(tex_id, &basalt_png).expect("valid BC7 mipmapped texture");

    // Package cooked `.mrk` containers into an LZ4 `.mrkpak` shipping archive (`AST-009`).
    let mut pak_builder = MrkPackBuilder::new();
    pak_builder.add_asset(pillar_id, mrk_bytes.clone(), true);
    pak_builder.add_asset(tex_id, bc7_mrk, true);
    let pak_blob = pak_builder.build();
    let archive = MrkPackArchive::open(&pak_blob).expect("valid .mrkpak archive");
    assert_eq!(
        archive.extract(pillar_id).expect("extract pillar"),
        mrk_bytes
    );

    // Author M3 node-based PBR MaterialGraph -> Slang shader source (`SHD-006`).
    let _basalt_mat = MaterialAsset::standard_opaque("ObsidianBasalt", Vec3::splat(0.12), 0.7);
    let mut mat_graph = MaterialGraph::new("ObsidianGildedTrim");
    let c_albedo = mat_graph.add_node(MaterialNode::ConstantVec3(Vec3::new(0.12, 0.12, 0.14)));
    let c_rough = mat_graph.add_node(MaterialNode::ConstantFloat(0.35));
    let c_metal = mat_graph.add_node(MaterialNode::ConstantFloat(0.80));
    let c_emissive = mat_graph.add_node(MaterialNode::ConstantVec3(Vec3::ZERO));
    let _ = mat_graph.add_node(MaterialNode::PbrOutput {
        base_color: c_albedo,
        metallic: c_metal,
        roughness: c_rough,
        emissive: c_emissive,
    });
    let _slang_code = mat_graph
        .emit_slang_shader("csEvalBastionTrim")
        .expect("acyclic material graph");

    // Build M4 `HighEnd` virtualized Meshlet LOD DAG (`REN-H01`).
    let leaf_bounds: Vec<(Vec3, f32)> = clusters
        .iter()
        .map(|c| (c.bound_center, c.bound_radius))
        .chain([
            (Vec3::new(-6.0, 1.5, -12.0), 1.2),
            (Vec3::new(6.0, 1.5, -12.0), 1.2),
            (Vec3::new(0.0, 4.5, -20.0), 3.0),
        ])
        .collect();
    let dag = MeshletLodDag::build_from_leaf_bounds(&leaf_bounds);
    let _vis_sample = VisibilityId64::pack(0, 0, 1);
    let _hiz = HiZPyramid::build_from_reverse_z(4, 4, &[0.5_f32; 16]);

    // Cook Radiance `.hdr` skybox into `BC6H` UF16 blocks & sub-allocate on `GpuHeapSubAllocator` (`AST-003`, `GPU-005`).
    let sky_rgbe = encode_radiance_hdr(4, 4, &[Vec3::new(8.0, 5.0, 2.0); 16]);
    let (sw, sh, sky_hdr) = decode_radiance_hdr(&sky_rgbe).expect("valid Radiance .hdr");
    let sky_bc6h = compress_hdr_to_bc6h_uf16(sw, sh, &sky_hdr);
    let mut gpu_heap = GpuHeapSubAllocator::new(16 * 1024 * 1024, 32 * 1024 * 1024);
    let _sky_alloc = gpu_heap
        .allocate(sky_bc6h.len() as u64)
        .expect("sub-allocate sky BC6H");

    let mut sh_probe = ShProbe9::default();
    sh_probe.accumulate_directional(Vec3::Y, Vec3::splat(1.5));
    let _ = sh_probe.evaluate_irradiance(Vec3::Y);
    let _ = RenderQualitySettings::default().scaled_render_extent(3840, 2160);
    let _ = VolumetricAtmosphereConfig::default();
    let _ = PostProcessConfig::default();
    let _ = GpuPunctualLight::point(Vec3::Y * 3.0, Vec3::ONE, 20.0, 15.0, 0.08, true);
    let _ = build_camera_view_proj_matrix(
        Vec3::new(0.0, 2.0, 5.0),
        Vec3::NEG_Z,
        Vec3::X,
        Vec3::Y,
        60.0_f32.to_radians(),
        16.0 / 9.0,
        0.05,
    );
    let mut vsm_cache = VirtualShadowMapCache::default();
    let _ = vsm_cache.request_page(64, 64);

    // Exercise v1.0 Solari SVGF denoiser, Bevy Plugin/AppBuilder, Avian PhysicsSyncBridge, and C# host bridge.
    let mut svgf = SvgfDenoiser::new(2, 2);
    let _ = svgf.denoise_frame(
        &[SvgfPixelSample {
            radiance: Vec3::splat(1.2),
            linear_depth: 4.0,
            normal: Vec3::Z,
            roughness: 0.4,
        }; 4],
        2,
    );
    let mut plugin_app = AppBuilder::new();
    plugin_app.add_plugin(&BastionTelemetryPlugin);
    let cs_ent = CSharpHostBridge::world_spawn(
        &mut plugin_app.world,
        FfiVec3 {
            x: 0.0,
            y: 2.0,
            z: 0.0,
        },
    );
    let _ = CSharpHostBridge::world_despawn(&mut plugin_app.world, cs_ent);
    plugin_app.step_frame(1.0 / 60.0);

    // Exercise v1.1 JPEG + Ogg/ADPCM codecs, 3-channel MSDF atlas, FSR upscaler, and PostProcessStack.
    let jpg = encode_rgba8_to_jpeg(8, 8, &[180u8; 8 * 8 * 4], 90).expect("encode JPEG");
    let _ = decode_jpeg_to_rgba8(&jpg).expect("decode JPEG");
    let ogg = encode_ogg_adpcm(48_000, 1, &[0.25f32; 64], 0xBA57);
    let _ = decode_ogg_audio(&ogg).expect("decode OggS ADPCM");
    let msdf = build_default_msdf_atlas(16, 4.0);
    let _ = msdf.sample_coverage('L', Vec2::new(0.25, 0.40), 12.0);
    let mut fsr = FsrTemporalUpscaler::new(4, 4);
    let up_hdr = fsr.upscale_frame(&UpscaleInput {
        render_width: 2,
        render_height: 2,
        linear_hdr: &[Vec3::splat(1.5); 4],
        motion_vectors_uv: &[Vec2::ZERO; 4],
        jitter_offset_px: Vec2::ZERO,
        reset_history: true,
    });
    let post = PostProcessStack::new(
        PostProcessSettings::default(),
        ColorGradingLut3D::identity(),
    );
    let _ = post.evaluate(4, 4, &up_hdr, &[5.0; 16], &[Vec2::ZERO; 16]);

    // Exercise v1.2 `WorldPos64` camera-relative extraction (`MATH-003`) & safe `extern "C"` C# ABI (`SCR-013`).
    let beacon = plugin_app.world.spawn();
    plugin_app
        .world
        .transforms
        .insert(beacon, Transform::IDENTITY);
    plugin_app
        .world
        .world_positions_64
        .insert(beacon, WorldPos64::from_f64(1_000_000.5, 2.0, -1_000_004.0));
    plugin_app.world.renderables.insert(
        beacon,
        Renderable {
            meshlet_asset_id: 1,
            material_slot: 0,
            cast_shadows: true,
            visible: true,
            culled: false,
        },
    );
    let cam64 = WorldPos64::from_f64(1_000_000.0, 0.0, -1_000_000.0);
    let mut rel_pkt = RenderExtractPacket::default();
    rel_pkt.extract_camera_relative(&plugin_app.world, cam64, cam64, 1.0);
    let cs_api = CSharpNativeApiTable::canonical();
    let empty_inp = configure_action_map().sample_frame(&RawInputState::new(), 0);
    with_csharp_host_context(&mut plugin_app.world, &empty_inp, || {
        let e = (cs_api.world_spawn)(FfiVec3 {
            x: 1.0,
            y: 1.0,
            z: -2.0,
        });
        let _ = (cs_api.vfx_spawn_burst)(
            FfiVec3 {
                x: 0.0,
                y: 1.5,
                z: -4.0,
            },
            8.0,
            4.0,
        );
        let _ = (cs_api.world_despawn)(e);
    });

    // Exercise v3.0 AI (`NavMesh` + `CrowdSimulator`), Terrain/Foliage, Sector Streaming, Rollback Netcode & GPU UI batches!
    let terrain = ClipmapTerrain::procedural_ridge_valley(16, 16, 4.0, 6.0);
    let _clipmap_verts = terrain.build_clipmap_rings(Vec3::ZERO, 2, 6);
    let foliage = FoliageScatterField::scatter_from_terrain(&terrain, 4.0, 0.35, 0xBA57);
    let _foliage_vis =
        foliage.cull_and_animate(Vec3::new(0.0, 3.0, 12.0), Vec3::NEG_Z, 40.0, Vec2::ONE, 0.5);
    let hf = monorok_physics::HeightFieldCollider::new(
        terrain.cols,
        terrain.rows,
        terrain.base_cell_size,
        &terrain.heights,
    );
    let navmesh = NavMesh::build_from_heightfield(&hf, &NavMeshBuildConfig::default());
    let _path = navmesh.find_path(Vec3::new(-8.0, 0.0, -8.0), Vec3::new(8.0, 0.0, 8.0));
    let mut crowd = CrowdSimulator::new(3.0);
    crowd.add_agent(None, Vec3::new(-2.0, 0.0, 0.0), 0.4, 3.0);
    crowd.add_agent(None, Vec3::new(2.0, 0.0, 0.0), 0.4, 3.0);
    crowd.set_agent_goal(0, Vec3::new(2.0, 0.0, 0.0), 0.2);
    crowd.set_agent_goal(1, Vec3::new(-2.0, 0.0, 0.0), 0.2);
    crowd.step(1.0 / 60.0);

    let mut streamer = WorldSectorStreamer::new(819.2, 1, 2, 4);
    let _stream_ev = streamer.update_observer(cam64, Vec3::NEG_Z);

    let mut timers = ScriptTimerScheduler::new();
    let _ = timers.schedule_once(0.1, "on_brazier_flare");
    let _ = timers.tick_and_collect_due(0.2);

    let mut rb = RollbackSession::new(RollbackConfig::default());
    let _ = rb.submit_local_input(0, empty_inp.clone(), 4);
    let net_raw = NetPacket {
        sequence: 1,
        ack: 0,
        ack_bits: 0,
        payload: NetPayload::Ping { sent_nanos: 100 },
    }
    .encode(b"bastion-session");
    let _ = NetPacket::decode(&net_raw, b"bastion-session").expect("valid MRKN packet");

    let stub_ui = StudioEditor::new().build_dock_ui_with_subsystems(
        &monorok_scene::Scene::new(SceneId(99), "Preview", "scenes/p.mrk"),
        &monorok_core::Profiler::default(),
        None,
        Some(&StudioSubsystemSummary {
            navmesh_polys: navmesh.polys.len(),
            crowd_agents: crowd.agents.len(),
            active_vfx_particles: 8,
            anim_state: "Patrol".to_string(),
            material_nodes: 5,
        }),
        1280.0,
        720.0,
        1.0,
    );
    let _ = build_ui_gpu_batches(&stub_ui, &msdf, None);

    // Exercise v3.1 Genre-Spectrum Pillars: RTS Lockstep (`Fix32`/`FlowField2D`/`FogOfWarGrid`),
    // 6-DOF Spaceflight + Lead Pip, Isometric Destructible `TilemapLayer`, 8-Way Y-Locked Billboards,
    // Acoustic `ReverbZone3D`, Temporal Eye-Adaptation, and Git-Dependency Shader Discovery!
    let _ = engine_shaders_dir();
    let lockstep_v = FixVec2::new(Fix32::from_int(3), Fix32::from_int(4));
    assert_eq!(lockstep_v.length(), Fix32::from_int(5));
    let mut rts_flow = FlowField2D::new(8, 8, 2.0, Vec2::ZERO);
    rts_flow.compute_for_goals(&[(7, 7)]);
    let _ = rts_flow.sample_flow_world(2.0, 2.0);
    let mut fow = FogOfWarGrid::new(8, 8);
    fow.reveal_sight_radius((2, 2), 4, |x, _z| x == 5);
    let _ = compute_squad_formation_slots(
        Vec2::ZERO,
        Vec2::new(0.0, 1.0),
        6,
        1.5,
        SquadFormation::Wedge,
    );

    let mut ship = SpaceflightState6Dof::default();
    ship.step(
        &SpaceflightConfig6Dof::default(),
        &SpaceflightInput {
            throttle_xyz: Vec3::new(0.0, 0.0, 1.0),
            pitch_yaw_roll: Vec3::new(0.15, -0.2, 0.0),
            afterburner: true,
            engine_kill_drift: false,
        },
        1.0 / 60.0,
    );
    let _ = compute_ballistic_lead_intercept(
        ship.position,
        ship.linear_velocity,
        320.0,
        Vec3::new(20.0, 4.0, -180.0),
        Vec3::new(-18.0, 0.0, 12.0),
    );

    let mut iso_map = TilemapLayer::new(8, 8, 0, 1);
    iso_map.set_tile(3, 3, 2, 10);
    let _ = iso_map.apply_explosion_damage(3, 3, 1, 15);
    let mut sprite_batch = SpriteBatcher::default();
    let _ = iso_map.emit_visible_sprites(
        TilemapProjection::IsometricDiamond,
        Vec2::new(64.0, 32.0),
        Vec2::new(-512.0, -512.0),
        Vec2::new(512.0, 512.0),
        0.25,
        4,
        4,
        &mut sprite_batch,
    );

    let (_sec8, _sheet5, flip_u) = select_8way_sprite_angle(Vec3::Z, Vec3::X);
    let _ = build_3d_billboard_quad(
        Vec3::ZERO,
        Vec2::new(1.2, 2.0),
        true,
        BillboardLockMode::CylindricalYAxis,
        Vec3::new(0.0, 8.0, 6.0),
        Vec3::Y,
        Vec2::ZERO,
        Vec2::ONE,
        flip_u,
    );
    let _ = evaluate_reverb_zones(
        &[ReverbZone3D {
            center: Vec3::ZERO,
            half_extents: Vec3::splat(6.0),
            blend_margin_m: 2.0,
            wet_mix: 0.65,
            feedback: 0.86,
            priority: 1,
        }],
        Vec3::new(2.0, 1.0, 0.0),
        0.1,
        0.4,
    );
    let _ = adapt_exposure_ev100_temporal(6.0, 12.0, 3.5, 1.1, 1.0 / 60.0);

    // Exercise v4.0+ `PhysicsWorld` (`Dual BroadPhase`, `IslandBuilder`, `Compound`/`Cylinder`,
    // `CharacterVirtual`, `VehicleConstraint` tracked tank, & `Ragdoll`)!
    let mut phys_v4 = PhysicsWorld::new();
    let _ = phys_v4.add_body(RigidBodyDesc {
        position: Vec3::new(0.0, -1.0, 0.0),
        velocity: Vec3::ZERO,
        half_extents: Vec3::new(30.0, 1.0, 30.0),
        inv_mass: 0.0,
        restitution: 0.05,
        friction: 0.8,
    });
    let hull_comp = phys_v4.register_compound(vec![CompoundSubShape {
        local_position: Vec3::ZERO,
        local_rotation: Quat::IDENTITY,
        shape: ColliderShape::Cylinder {
            half_height: 0.5,
            radius: 0.4,
        },
    }]);
    let tank_ch = phys_v4.add_shaped_body(
        RigidBodyDesc {
            position: Vec3::new(0.0, 1.0, 0.0),
            velocity: Vec3::ZERO,
            half_extents: Vec3::splat(1.0),
            inv_mass: 1.0 / 600.0,
            restitution: 0.05,
            friction: 0.7,
        },
        hull_comp,
    );
    let mut tank_v4 = VehicleConstraint::new(
        tank_ch,
        VehicleDriveMode::TrackedTank {
            turn_torque_scale: 1.0,
        },
        12_000.0,
        8_000.0,
        vec![
            WheelSettings::standard_corner(Vec3::new(-0.9, -0.1, -1.0), false, true),
            WheelSettings::standard_corner(Vec3::new(0.9, -0.1, -1.0), false, true),
        ],
    );
    tank_v4.step(
        &mut phys_v4,
        &VehicleControlInput {
            forward_input: 1.0,
            right_input: 0.2,
            brake_input: 0.0,
        },
        1.0 / 60.0,
    );
    let _rag = Ragdoll::spawn(
        &mut phys_v4,
        &Ragdoll::humanoid_preset(),
        Vec3::new(6.0, 0.5, 0.0),
        Quat::IDENTITY,
        Vec3::ZERO,
    );
    let _ = phys_v4.step_deterministic_parallel(&monorok_core::JobPool::new(2), 1.0 / 60.0);
    let _ = CharacterVirtual::default().extended_update(
        &mut phys_v4,
        Vec3::new(-4.0, 1.3, 0.0),
        Vec3::new(0.1, 0.0, 0.0),
        true,
        1.0 / 60.0,
        monorok_physics::SpatialQueryFilter::DEFAULT,
    );

    (clusters.len(), dag.nodes().len())
}

fn build_bastion_accessible_hud(meshlet_count: usize) -> usize {
    let a11y = AccessibilitySettings {
        ui_scale: 1.25,
        color_blind_mode: ColorBlindMode::Deuteranopia,
        captions_enabled: true,
        sfx_captions_enabled: true,
        motion_intensity_scale: 0.85,
    };
    let mut captions = CaptionQueue::new();
    captions.push(
        &a11y,
        "Citadel Warden",
        "The obsidian braziers awaken.",
        false,
        4.0,
    );
    let _bidi_runs = shape_bidi_runs(
        "Bastion Citadel",
        TextDirection::Ltr,
        &FontFallbackChain::default(),
    );

    let mut hud = UiTree::new(a11y.ui_scale);
    let _ = hud.add_child(
        UiNodeId(0),
        AccessRole::Heading,
        "Bastion — Obsidian Citadel",
        UiStyle {
            fixed_height: Some(36.0),
            ..UiStyle::default()
        },
        false,
    );
    hud.compute_layout(3840.0, 2160.0);
    let diag = DiagnosticOverlay::build(
        &OverlayTelemetry {
            adapter_name: "Bastion Reference".to_string(),
            active_tier: RenderTier::HighEnd,
            avg_frame_ms: 2.1,
            p95_frame_ms: 2.8,
            visible_meshlets: meshlet_count as u32,
            culled_meshlets: 0,
            aliased_vram_saved_bytes: 21 * 1024 * 1024,
            active_audio_voices: 1,
            hot_reload_count: 0,
        },
        3840.0,
        2160.0,
        1.0,
    );
    hud.export_accessibility_tree().len() + diag.quad_count + captions.active_captions().len()
}

fn seed_bastion_world_and_studio_pie() -> (World, Entity, DeterministicSchedule) {
    let mut world = World::new();
    let player_entity = world.spawn();
    world
        .transforms
        .insert(player_entity, Transform::from_xyz(0.0, 2.0, 0.0));
    world
        .velocities
        .insert(player_entity, Velocity::from_linear(Vec3::ZERO));
    world.physics_bodies.insert(
        player_entity,
        PhysicsBody {
            mode: RigidBodyMode::Dynamic,
            mass: 82.0,
            restitution: 0.1,
            grounded: false,
            sleeping: false,
        },
    );
    world.renderables.insert(
        player_entity,
        Renderable {
            meshlet_asset_id: 101,
            material_slot: 1,
            cast_shadows: true,
            visible: true,
            culled: false,
        },
    );
    world.audio_emitters.insert(
        player_entity,
        AudioEmitter {
            bus_id: 1,
            gain_db: -3.0,
            occluded: false,
            attenuation: 1.0,
        },
    );

    let mut citadel =
        deserialize_scene_from_mrks(CITADEL_SCENE_MRKS).expect("valid citadel.mrks text scene");
    let citadel_bin = encode_scene_binary_payload(&citadel);
    let _citadel_from_bin =
        decode_scene_binary_payload(&citadel_bin).expect("valid SceneBinary roundtrip");

    // Verify M3 `StudioEditor` instant Play-in-Editor (`PIE`) snapshot & bit-exact restore (`TOOL-004`).
    let mut studio = StudioEditor::new();
    let mut mem_tracker = MemoryBudgetTracker::new();
    mem_tracker.record_alloc(SubsystemTag::Scene, citadel_bin.len() as u64);
    studio.memory_budgets = mem_tracker;
    let baseline_hash = world.state_hash();
    assert!(studio.enter_play_in_editor(&citadel, &world));
    let temp_probe = world.spawn();
    world
        .transforms
        .insert(temp_probe, Transform::from_xyz(99.0, 99.0, 99.0));
    assert!(studio.stop_play_in_editor(&mut citadel, &mut world));
    assert_eq!(world.state_hash(), baseline_hash);

    let mut scenes = SceneManager::new();
    scenes.register_scene(citadel);
    scenes
        .switch_scene(SceneId(1), &mut world)
        .expect("citadel scene registered");

    let mut schedule = DeterministicSchedule::new();
    schedule
        .add_system(CapturePreviousTransformSystem)
        .add_system(PhysicsIntegrationSystem)
        .add_system(AcousticOcclusionSystem::default())
        .add_system(RenderCullAndSortSystem::default());

    (world, player_entity, schedule)
}

fn seed_bastion_physics() -> (PhysicsWorld, BodyHandle) {
    let mut physics = PhysicsWorld::new();
    physics.add_body(RigidBodyDesc {
        position: Vec3::new(0.0, -1.0, 0.0),
        velocity: Vec3::ZERO,
        half_extents: Vec3::new(50.0, 1.0, 50.0),
        inv_mass: 0.0,
        restitution: 0.1,
        friction: 0.8,
    });
    // v2.0 BVH-accelerated TriMesh ramp + GJK/EPA ConvexHull relic + CCD projectile!
    let ramp_mesh = physics.register_trimesh(
        vec![
            Vec3::new(-4.0, 0.0, -10.0),
            Vec3::new(4.0, 0.0, -10.0),
            Vec3::new(4.0, 1.2, -14.0),
            Vec3::new(-4.0, 1.2, -14.0),
        ],
        &[0, 1, 2, 0, 2, 3],
    );
    let _ramp = physics.add_shaped_body(
        RigidBodyDesc {
            position: Vec3::ZERO,
            velocity: Vec3::ZERO,
            half_extents: Vec3::new(4.0, 1.0, 2.0),
            inv_mass: 0.0,
            restitution: 0.1,
            friction: 0.8,
        },
        ramp_mesh,
    );
    let relic_hull = physics.register_convex_hull(vec![
        Vec3::new(-0.4, -0.4, -0.4),
        Vec3::new(0.4, -0.4, -0.4),
        Vec3::new(0.0, -0.4, 0.4),
        Vec3::new(0.0, 0.5, 0.0),
    ]);
    let _relic = physics.add_shaped_body(
        RigidBodyDesc {
            position: Vec3::new(-3.0, 2.5, -4.0),
            velocity: Vec3::ZERO,
            half_extents: Vec3::splat(0.4),
            inv_mass: 0.5,
            restitution: 0.15,
            friction: 0.75,
        },
        relic_hull,
    );
    let crate_body = physics.add_body(RigidBodyDesc {
        position: Vec3::new(0.0, 5.0, -4.0),
        velocity: Vec3::new(1.5, 0.0, 0.0),
        half_extents: Vec3::new(0.6, 0.6, 0.6),
        inv_mass: 0.2,
        restitution: 0.25,
        friction: 0.65,
    });
    physics.set_body_ccd(crate_body, true);
    (physics, crate_body)
}

fn build_bastion_anim_state_machine() -> (Skeleton, AnimStateMachine) {
    let mut skel = Skeleton::new();
    let root = skel
        .add_joint("Pelvis", None, Transform::IDENTITY, Mat4::IDENTITY)
        .expect("valid root joint");
    let _cloak = skel
        .add_joint(
            "CloakTip",
            Some(root),
            Transform::from_xyz(0.0, 1.2, 0.0),
            Mat4::IDENTITY,
        )
        .expect("valid child joint");

    let mut sm = AnimStateMachine::new();
    let st_idle = sm.add_state(AnimStateNode {
        name: "Idle".to_string(),
        motion: AnimStateMotion::Clip {
            clip: AnimationClip::new("Idle", 1.0),
            looping: true,
        },
        notifies: Vec::new(),
    });
    let st_patrol = sm.add_state(AnimStateNode {
        name: "Patrol".to_string(),
        motion: AnimStateMotion::Clip {
            clip: AnimationClip::new("Patrol", 0.5),
            looping: true,
        },
        notifies: vec![AnimNotifyMarker {
            time_sec: 0.20,
            tag: "footstep_stone".to_string(),
        }],
    });
    sm.add_transition(AnimTransition {
        from_state: st_idle,
        to_state: st_patrol,
        conditions: vec![TransitionCondition::FloatGreater(
            "move_speed".to_string(),
            0.5,
        )],
        blend_duration_sec: 0.12,
        inertialize_half_life_sec: 0.04,
    });
    sm.set_float("move_speed", 3.2);
    (skel, sm)
}

fn update_bastion_spatial_audio(
    physics: &PhysicsWorld,
    crate_body: BodyHandle,
    player_pos: Vec3,
    audio_mixer: &mut SpatialAudioMixer,
) {
    if let Some(crate_state) = physics.body(crate_body) {
        let (azimuth_deg, _atten) =
            spatialize_emitter_3d(player_pos, Vec3::X, crate_state.position, 0.08);
        audio_mixer.panner.set_azimuth(azimuth_deg);
        let ray_dir = crate_state.position - player_pos;
        let occluded = physics
            .cast_ray(player_pos, ray_dir, ray_dir.length())
            .is_some_and(|hit| hit.body != crate_body);
        audio_mixer
            .occlusion
            .set_cutoff(DEFAULT_SAMPLE_RATE, if occluded { 900.0 } else { 8_500.0 });
    }
}

fn init_director_vm(world: &mut World, input: &monorok_input::DeterministicInputFrame) -> LuauVm {
    let mut vm = LuauVm::new(SandboxPolicy::default());
    vm.load_or_reload("bastion_director.luau", BASTION_DIRECTOR_LUAU, world, input)
        .expect("valid Luau director script");
    vm.call("on_setup", &[], world, input)
        .expect("director setup succeeds");
    vm
}

fn step_high_end_rt_and_restir(
    accel: &mut AccelStructureManager,
    gi_cache: &mut WorldRadianceCache,
    static_blas: monorok_render::BlasId,
    skin_blas: monorok_render::BlasId,
    rng: &mut DeterministicRng,
    player_pos: Vec3,
) -> Vec3 {
    let _ = accel.queue_skinned_refit(skin_blas);
    let _ = accel.build_frame_tlas(&[
        TlasInstance {
            blas: static_blas,
            world_from_local: Mat4::IDENTITY,
            instance_custom_index: 0,
            mask: 0xFF,
        },
        TlasInstance {
            blas: skin_blas,
            world_from_local: Mat4::from_scale_rotation_translation(
                Vec3::ONE,
                Quat::IDENTITY,
                player_pos,
            ),
            instance_custom_index: 1,
            mask: 0xFF,
        },
    ]);

    let mut reservoir = RestirReservoir::new();
    for brazier_x in [-6.0_f32, 6.0_f32] {
        let sample = RestirSample {
            emitter_position: Vec3::new(brazier_x, 1.5, -12.0),
            radiance: Vec3::new(14.0, 9.5, 4.0),
            target_pdf: 3.2,
        };
        let _ = reservoir.update(sample, 6.4, rng);
    }
    reservoir.clamp_confidence(20);
    let direct_rad = reservoir.finalize_weight();
    gi_cache.inject_radiance(player_pos, direct_rad * 0.25);
    gi_cache.query_irradiance(player_pos)
}

/// Executes `ticks` deterministic frames of the Bastion M0–M4 vertical slice.
///
/// # Panics
/// Panics if device texture allocation, script setup, or command submission fails.
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn run_bastion_vertical_slice(ticks: u64) -> BastionRunSummary {
    let mut clock = FixedClock::new(FixedClock::HZ_60_NANOS);
    let env = SceneEnvironment::default();
    let mut platform = DesktopPlatform::new(
        WindowConfig {
            title: "Bastion — Monorok Desktop Reference".to_string(),
            width: 3840,
            height: 2160,
            ..WindowConfig::default()
        },
        AudioStreamConfig::default(),
    );
    let mut action_map = configure_action_map();
    let mut raw_input = RawInputState::new();
    let mut jump_buffer = InputBuffer::new();
    let mut coyote = CoyoteTimer::new(6);

    let (cooked_meshlets, dag_lod_nodes) = cook_bastion_pak_materials_and_high_end_dag();
    let a11y_ui_nodes = build_bastion_accessible_hud(cooked_meshlets);
    let (mut world, player_entity, mut schedule) = seed_bastion_world_and_studio_pie();
    let (mut physics, crate_body) = seed_bastion_physics();
    let controller = CharacterController::default();

    let mut luau_vm = init_director_vm(&mut world, &action_map.sample_frame(&raw_input, 0));
    let mut audio_mixer = SpatialAudioMixer::new(DEFAULT_SAMPLE_RATE, 4_200.0, -18.0, 0.32, -4.5);
    let mut spatial_graph = SpatialAudioGraph::new(DEFAULT_SAMPLE_RATE);
    let sfx_bank = synthesize_builtin_sfx_bank(DEFAULT_SAMPLE_RATE);
    let _music_slot = spatial_graph.spawn_voice(SpatialVoiceDesc {
        clip_id: 2,
        bus: AudioBus::Music,
        gain_db: -8.0,
        spatialized: false,
        looping: true,
        ..SpatialVoiceDesc::default()
    });
    let (bastion_skel, mut anim_sm) = build_bastion_anim_state_machine();
    let mut anim_pose = Vec::new();
    let mut vfx_brazier = VfxSimulation::with_capacity(
        128,
        0xBA57,
        ParticleEmitterDesc {
            origin: Vec3::new(0.0, 1.5, -12.0),
            ..ParticleEmitterDesc::default()
        },
    );
    let mono_block = [0.25f32; 128];
    let mut stereo_block = [0.0f32; 256];

    let mut gpu = Vulkan13Device::new("Vulkan 1.3 Desktop Reference Adapter");
    let (frame_graph, _tier) =
        FrameGraph::build_tiered_pipeline(&mut gpu, RenderTier::HighEnd, 3840, 2160, 2_048)
            .expect("HighEnd frame graph allocates textures");
    let (_compiled, fg_report) = frame_graph.compile_with_report();
    let aliased_vram_saved_bytes = fg_report
        .unaliased_transient_bytes
        .saturating_sub(fg_report.aliased_transient_bytes);

    let mut accel = AccelStructureManager::new();
    let static_blas = accel.register_static_blas(4_096);
    let skin_blas = accel.register_skinned_blas(1_024);
    let mut gi_cache = WorldRadianceCache::new(2.0);
    let mut restir_rng = DeterministicRng::new(0xBA57_1004);
    let mut head_gaze = Quat::IDENTITY;

    let mut extract_packet = RenderExtractPacket::default();
    let mut replay = ReplayLog::new(0x4D4F_4E4F);
    let dt = clock.dt_seconds();
    let mut last_combined_digest = 0u64;
    let mut last_fence = 0u64;

    for tick in 0..ticks {
        platform.poll_os_input(&mut raw_input, tick);
        let input_frame = action_map.sample_frame_stateful(&raw_input, tick);
        jump_buffer.record_frame(&input_frame);

        let player_pos_pre = world
            .entity(player_entity)
            .map_or(Vec3::ZERO, monorok_ecs::EntityView::position);
        let probe_pre =
            controller.move_and_slide(&physics, player_pos_pre, Vec3::new(0.0, -0.05, 0.0));
        coyote.update(probe_pre.grounded);

        if let Some(vel) = world.velocities.get_mut_tracked(player_entity, tick) {
            vel.linear.z = -input_frame.axis_f32(ACTION_MOVE_FORWARD) * 5.0;
            vel.linear.x = input_frame.axis_f32(ACTION_STRAFE) * 4.0;
            if coyote.can_jump() && jump_buffer.consume_buffered_press(ACTION_JUMP, tick, 8) {
                vel.linear.y = 4.5;
                coyote.consume();
            }
        }

        luau_vm
            .call(
                "on_fixed_update",
                &[LuauValue::Number(f64::from(dt))],
                &mut world,
                &input_frame,
            )
            .expect("director fixed_update succeeds");

        schedule.step(&mut world, dt);
        let physics_step = physics.step_deterministic(dt);

        let player_pos = world
            .entity(player_entity)
            .map_or(Vec3::ZERO, monorok_ecs::EntityView::position);
        let move_probe =
            controller.move_and_slide(&physics, player_pos, Vec3::new(0.0, -0.05, 0.0));
        let (_knee, foot_ik) = solve_two_bone_ik_positions(
            move_probe.new_position,
            0.45,
            0.45,
            Vec3::new(player_pos.x, 0.0, player_pos.z),
            player_pos + Vec3::NEG_Z,
        );
        head_gaze = solve_damped_look_at_quat(
            head_gaze,
            player_pos + Vec3::new(0.0, 1.6, 0.0),
            Vec3::new(0.0, 4.5, -20.0),
            1.1,
            12.0,
            dt,
        );
        let gi_irradiance = step_high_end_rt_and_restir(
            &mut accel,
            &mut gi_cache,
            static_blas,
            skin_blas,
            &mut restir_rng,
            player_pos,
        );

        let _joined_active = query_join_2(&world.transforms, &world.velocities).count();
        anim_sm.step(&bastion_skel, dt, &mut anim_pose);
        let mut banner_chain = [
            player_pos + Vec3::new(0.0, 1.8, 0.0),
            player_pos + Vec3::new(0.0, 1.3, 0.2),
            player_pos + Vec3::new(0.0, 0.8, 0.4),
        ];
        let _ik_err = solve_fabrik_chain(
            &mut banner_chain,
            player_pos + Vec3::new(0.2, 0.7, 0.6),
            Some(1.1),
            1e-3,
            8,
        );
        vfx_brazier.step(dt);

        spatial_graph.set_listener(AudioListener3d {
            position: player_pos,
            right: Vec3::X,
            velocity: Vec3::ZERO,
            ..AudioListener3d::default()
        });
        for _notify in anim_sm.drain_notifies() {
            let (obs, _fc) =
                compute_multi_ray_obstruction(player_pos, Vec3::X, banner_chain[2], |o, d| {
                    let delta = d - o;
                    let len = delta.length();
                    len > 0.05 && physics.cast_ray(o, delta / len, len).is_some()
                });
            let _ = spatial_graph.spawn_voice(SpatialVoiceDesc {
                clip_id: 0,
                bus: AudioBus::Sfx,
                gain_db: -4.0,
                position: player_pos,
                obstruction: obs,
                ..SpatialVoiceDesc::default()
            });
            vfx_brazier.emit_burst(4);
        }
        let sfx_refs: [&[f32]; 4] = [&sfx_bank[0], &sfx_bank[1], &sfx_bank[2], &sfx_bank[3]];
        spatial_graph.render_stereo_block(&sfx_refs, &mut stereo_block);
        update_bastion_spatial_audio(&physics, crate_body, player_pos, &mut audio_mixer);
        audio_mixer.process_mono_to_stereo(&mono_block, &mut stereo_block);
        extract_packet.extract_from_world(&world, clock.alpha());
        last_fence = frame_graph
            .execute(&mut gpu)
            .expect("frame graph submits cleanly");
        clock.advance_single_tick();

        let mut digest = Fnv64Hasher::new();
        for h in [world.state_hash(), physics_step.state_hash] {
            digest.write_u64(h);
        }
        digest.write_vec3(foot_ik);
        digest.write_vec3(banner_chain[2]);
        digest.write_u64(vfx_brazier.active_count() as u64);
        digest.write_quat(head_gaze);
        digest.write_vec3(gi_irradiance);
        last_combined_digest = digest.finish();
        replay.record_frame(input_frame, last_combined_digest);
    }

    BastionRunSummary {
        ticks_executed: clock.tick,
        gpu_fence_value: last_fence,
        compiled_barriers: fg_report.total_barriers,
        aliased_vram_saved_bytes,
        cooked_meshlets,
        dag_lod_nodes,
        a11y_ui_nodes,
        sun_illuminance_lux: env.sun_illuminance_lux as u32,
        final_combined_digest: last_combined_digest,
        replay_session_digest: replay.session_digest(),
    }
}

struct InteractiveBastionWindow {
    hero: monorok_ecs::Entity,
    torch_light: monorok_ecs::Entity,
    time_sec: f32,
}

impl Game for InteractiveBastionWindow {
    fn setup(ctx: &mut EngineContext) -> Self {
        // Courtyard stone floor slab.
        let floor = ctx.spawn_lit_mesh(Vec3::new(0.0, -0.25, -4.0), 0);
        if let Some(tr) = ctx.world.transforms.get_mut(floor) {
            tr.scale = Vec3::new(24.0, 0.5, 24.0);
        }
        // Clearcoat gilded monolith hero.
        let hero = ctx.spawn_lit_mesh(Vec3::new(0.0, 1.0, -4.5), 1);
        if let Some(r) = ctx.world.renderables.get_mut(hero) {
            r.material_slot = 1;
        }
        // Animated skinned `.glb` sentinel automatically deforming & refitting its GPU BLAS!
        let skinned_glb = encode_glb_skinned_scene(
            &ExtractedGlbMesh {
                positions: vec![
                    Vec3::new(-0.4, 0.0, 0.0),
                    Vec3::new(0.4, 0.0, 0.0),
                    Vec3::new(0.0, 1.8, 0.0),
                ],
                normals: vec![Vec3::Z; 3],
                uvs: vec![Vec2::ZERO, Vec2::new(1.0, 0.0), Vec2::new(0.5, 1.0)],
                joint_indices: Vec::new(),
                joint_weights: Vec::new(),
                indices: vec![0, 1, 2],
            },
            &GlbPbrMaterial::default(),
        );
        let _ = ctx.spawn_glb_scene_hierarchy(
            &skinned_glb,
            Transform::from_xyz(-2.2, 0.0, -5.0),
            20,
            None,
        );

        let torch_light = ctx.spawn_point_light(
            Vec3::new(2.0, 2.2, -3.2),
            PointLight {
                color: Vec3::new(1.0, 0.62, 0.24),
                intensity_lumens: 22.0,
                range_m: 16.0,
                source_radius_m: 0.08,
                cast_shadows: true,
            },
        );
        let _ = ctx.spawn_spot_light(
            Vec3::new(-2.5, 4.0, -2.0),
            Vec3::new(0.45, -0.8, -0.4),
            SpotLight {
                color: Vec3::new(0.45, 0.75, 1.0),
                intensity_lumens: 32.0,
                range_m: 22.0,
                inner_cone_rad: 0.25,
                outer_cone_rad: 0.55,
                source_radius_m: 0.06,
                cast_shadows: true,
            },
        );
        ctx.play_music_loop(monorok::AudioClipId::WARM_PAD_LOOP, -8.0, 0.5);
        let _ = ctx.ui_tree.add_child(
            UiNodeId(0),
            AccessRole::Heading,
            "MONOROK V6.5 renderer RT + RESTIR + GI + VOLUMETRICS",
            UiStyle {
                fixed_width: Some(420.0),
                fixed_height: Some(28.0),
                padding: 6.0,
                ..UiStyle::default()
            },
            false,
        );
        Self {
            hero,
            torch_light,
            time_sec: 0.0,
        }
    }

    fn fixed_update(&mut self, ctx: &mut EngineContext, dt: f32) {
        self.time_sec += dt;
        let dx = ctx.axis(ActionId(1)) * 5.0 * dt;
        let dz = -ctx.axis(ActionId(2)) * 5.0 * dt;
        ctx.translate(self.hero, Vec3::new(dx, 0.0, dz));
        if let Some(tr) = ctx.world.transforms.get_mut(self.torch_light) {
            tr.position.x = (self.time_sec * 1.4).cos() * 2.4;
            tr.position.z = -4.5 + (self.time_sec * 1.4).sin() * 2.4;
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if let Some([_, out_arg, ..]) = args.windows(2).find(|w| w[0] == "--render-gallery") {
        let out_dir = std::path::Path::new(out_arg);
        let files = showcase::render_showcase_gallery(out_dir)
            .expect("hardware ray-traced showcase gallery rendered cleanly");
        for f in files {
            println!("Rendered showcase PNG: {}", f.display());
        }
        return;
    }

    if let Some([_, out_arg, ..]) = args.windows(2).find(|w| w[0] == "--render-tunnels") {
        let out_path = std::path::Path::new(out_arg);
        showcase::render_acoustic_tunnels_preview(out_path)
            .expect("acoustic tunnels preview rendered cleanly");
        println!("Rendered acoustic tunnels PNG: {}", out_path.display());
        return;
    }

    let want_tunnels = args.iter().any(|a| a == "--tunnels" || a == "--acoustic");
    let want_showcase = want_tunnels || args.iter().any(|a| a == "--showcase" || a == "--window");
    let want_legacy_window = args.iter().any(|a| a == "--bastion-window");
    let max_frames = args
        .windows(2)
        .find(|w| w[0] == "--frames")
        .and_then(|w| w[1].parse::<u64>().ok());

    if want_showcase {
        showcase::set_initial_showcase_preset(
            want_tunnels.then_some(showcase::ShowcasePreset::AcousticTunnels),
        );
        let engine = Engine {
            window: WindowConfig {
                title: "Monorok v6.5 — Interactive Renderer Showcase".to_string(),
                width: 1600,
                height: 900,
                borderless_fullscreen: false,
                dpi_scale_percent: 100,
                hdr_scrgb: true,
            },
            fixed_dt_nanos: FixedClock::HZ_60_NANOS,
        };
        let summary = engine
            .run_windowed::<showcase::InteractiveShowcase>(true, max_frames)
            .expect("interactive renderer showcase window ran cleanly");
        println!(
            "Monorok renderer Showcase closed cleanly after {} frames ({} fixed ticks)",
            summary.frames_rendered, summary.fixed_ticks_run
        );
        return;
    }

    if want_legacy_window {
        let summary = Engine::default()
            .with_title("Bastion — Monorok Live Vulkan 1.3 Desktop")
            .run_windowed::<InteractiveBastionWindow>(true, max_frames)
            .expect("interactive desktop window ran cleanly");
        println!(
            "Bastion windowed session closed cleanly after {} frames ({} fixed ticks)",
            summary.frames_rendered, summary.fixed_ticks_run
        );
        return;
    }

    let run_a = run_bastion_vertical_slice(60);
    let run_b = run_bastion_vertical_slice(60);
    assert_eq!(
        run_a, run_b,
        "Monorok deterministic replay invariant violated"
    );

    let vk_probe = Vulkan13Device::new_hardware_or_headless(false);
    let dx12_probe = Dx12Device::new_hardware_or_headless(false);
    println!("Monorok Engine — game-bastion M0–M4 vertical slice verified");
    println!(
        "  Vulkan 1.3 adapter    : {} (live_hw={})",
        vk_probe.adapter_name(),
        vk_probe.is_hardware_backed()
    );
    println!(
        "  DirectX 12 adapter    : {} (live_hw={})",
        dx12_probe.adapter_name(),
        dx12_probe.is_hardware_backed()
    );
    println!(
        "  Ticks simulated       : {} (60 Hz fixed clock + Luau director + Studio PIE)",
        run_a.ticks_executed
    );
    println!(
        "  Meshlets / DAG / A11y : {} meshlet(s) · {} DAG node(s) · {} UI/caption item(s)",
        run_a.cooked_meshlets, run_a.dag_lod_nodes, run_a.a11y_ui_nodes
    );
    println!("  Compiled RHI barriers : {}", run_a.compiled_barriers);
    println!(
        "  Aliased VRAM saved    : {} MiB",
        run_a.aliased_vram_saved_bytes / (1024 * 1024)
    );
    println!("  Timeline semaphore    : {}", run_a.gpu_fence_value);
    println!(
        "  World + Physics FNV-1a: 0x{:016X}",
        run_a.final_combined_digest
    );
    println!(
        "  Replay session digest : 0x{:016X}",
        run_a.replay_session_digest
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bastion_vertical_slice_replays_bit_identically() {
        let first = run_bastion_vertical_slice(60);
        let second = run_bastion_vertical_slice(60);
        assert_eq!(first, second);
        assert_eq!(first.ticks_executed, 60);
        assert_eq!(first.gpu_fence_value, 60);
        assert!(first.compiled_barriers >= 5);
        assert!(first.aliased_vram_saved_bytes > 0);
        assert!(first.dag_lod_nodes >= 7);
        assert!(first.a11y_ui_nodes >= 3);
    }

    #[test]
    fn interactive_showcase_cycles_all_5_presets_weather_and_live_hud_cleanly() {
        let sphere = showcase::build_uv_sphere_mesh(16, 24, 0.5);
        assert!(sphere.indices.len() >= 36);
        let n0 = sphere.normals[0];
        assert!((Vec3::new(n0[0], n0[1], n0[2]).length() - 1.0).abs() < 1e-4);

        let lens = showcase::build_biconvex_lens_mesh(8, 20, 0.5, 0.22);
        assert!(lens.indices.len() >= 36);
        let goblet = showcase::build_fluted_goblet_mesh(24, 8, 0.45, 1.0);
        assert!(goblet.indices.len() >= 36);
        let cyl = showcase::build_smooth_cylinder_mesh(16, 0.4, 1.0);
        assert!(cyl.indices.len() >= 36);

        let mut ctx = EngineContext::default();
        let mut sc = showcase::InteractiveShowcase::setup(&mut ctx);
        assert_eq!(
            sc.active_preset(),
            showcase::ShowcasePreset::OpticsAndCornellLab
        );
        assert!((sc.glass_ior() - 1.52).abs() < 1e-4);

        for preset in showcase::ShowcasePreset::ALL {
            sc.load_preset(&mut ctx, preset);
            sc.update(&mut ctx, 1.0 / 60.0);
            assert!(ctx.world.renderables.len() >= 8);
        }
        for mode in monorok::WeatherMode::ALL {
            ctx.environment.weather_mode = mode;
            ctx.environment.weather_intensity = 0.85;
            sc.update(&mut ctx, 1.0 / 60.0);
        }
        sc.load_preset(&mut ctx, showcase::ShowcasePreset::WeatherCourtyard);
        ctx.environment.weather_mode = monorok::WeatherMode::SnowBlizzard;
        ctx.environment.weather_intensity = 0.92;
        assert!(sc.physics_orb_count() >= 3);
        for _ in 0..24 {
            sc.update(&mut ctx, 1.0 / 60.0);
        }
        assert_ne!(ctx.assets.surface_stamps(), []);
        for style in monorok::ArtStyleMode::ALL {
            ctx.environment.art_style = style;
            sc.update(&mut ctx, 1.0 / 60.0);
        }

        // Also verify off-screen Vulkan 1.3 renderer showcase window execution!
        let offscreen = Engine {
            window: WindowConfig {
                title: "Monorok Showcase Offscreen Test".to_string(),
                width: 320,
                height: 180,
                borderless_fullscreen: false,
                dpi_scale_percent: 100,
                hdr_scrgb: false,
            },
            fixed_dt_nanos: FixedClock::HZ_60_NANOS,
        }
        .run_windowed::<showcase::InteractiveShowcase>(false, Some(3))
        .expect("offscreen showcase window runs cleanly");
        assert_eq!(offscreen.frames_rendered, 3);
    }
}
