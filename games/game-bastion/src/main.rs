#![forbid(unsafe_code)]
//! `game-bastion`: Reference vertical-slice desktop executable built in 100% Safe Rust
//! exercising the entire Monorok Engine stack: ECS, Scene/Prefabs, Input, Jolt Physics +
//! `CharacterController`, Spatial Audio + `VoicePool`, `.mrk` Assets, Slang Shader layout,
//! Two-Bone IK Animation, Retained Flexbox UI, Luau Scripting VM, Tiered `FrameGraph`, and
//! bit-exact FNV-1a Replay verification.

use monorok::{Engine, EngineContext, Game, SceneEnvironment};
use monorok_anim::solve_two_bone_ik_positions;
use monorok_assets::{
    build_meshlets, cook_png_to_mipmapped_bc7_mrk, encode_glb_mesh, encode_rgba8_to_png,
    extract_glb_mesh, pack_meshlet_set_binary, pack_mrk_container, AssetKind, ExtractedGlbMesh,
};
use monorok_audio::{spatialize_emitter_3d, SpatialAudioMixer, DEFAULT_SAMPLE_RATE};
use monorok_core::{FixedClock, Fnv64Hasher, StableId, Vec2, Vec3};
use monorok_ecs::{
    AcousticOcclusionSystem, AudioEmitter, CapturePreviousTransformSystem, DeterministicSchedule,
    Entity, PhysicsBody, PhysicsIntegrationSystem, RenderCullAndSortSystem, Renderable,
    RigidBodyMode, Transform, Velocity, World,
};
use monorok_input::{
    ActionId, ActionKind, ActionMap, GamepadAxis, InputSource, KeyCode, MouseButton, RawInputState,
};
use monorok_jolt::{BodyHandle, CharacterController, JoltWorld, RigidBodyDesc};
use monorok_platform::{AudioStreamConfig, DesktopPlatform, WindowConfig};
use monorok_render::{
    DiagnosticOverlay, FrameGraph, HiZPyramid, OverlayTelemetry, RenderExtractPacket, RenderTier,
    VisibilityId64,
};
use monorok_replay::ReplayLog;
use monorok_rhi::GraphicsDevice;
use monorok_rhi_vk::Vulkan13Device;
use monorok_scene::{Scene, SceneId, SceneManager};
use monorok_script::{LuauValue, LuauVm, SandboxPolicy};
use monorok_shader::MaterialAsset;
use monorok_ui::{AccessRole, UiNodeId, UiStyle, UiTree};

const BASTION_DIRECTOR_LUAU: &str = include_str!("../scripts/bastion_director.luau");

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

fn cook_procedural_bastion_pillar_and_hud() -> (usize, usize) {
    let glb = encode_glb_mesh(&ExtractedGlbMesh {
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
    });
    let mesh = extract_glb_mesh(&glb).expect("valid procedural .glb mesh");
    let clusters = build_meshlets(&mesh.positions, &mesh.indices).expect("valid quad mesh");
    let _mrk_bytes = pack_mrk_container(
        AssetKind::MeshletClusterSet,
        StableId::from_path("meshes/bastion_pillar.glb"),
        &pack_meshlet_set_binary(&clusters),
    );

    let basalt_png = encode_rgba8_to_png(4, 4, &[32u8; 4 * 4 * 4]).expect("valid 4x4 PNG");
    let (_bc7_mrk, _mips) = cook_png_to_mipmapped_bc7_mrk(
        StableId::from_path("textures/obsidian_basalt.png"),
        &basalt_png,
    )
    .expect("valid BC7 mipmapped texture");
    let _basalt_mat = MaterialAsset::standard_opaque("ObsidianBasalt", Vec3::splat(0.12), 0.7);
    let _vis_sample = VisibilityId64::pack(0, 0, 1);
    let _hiz = HiZPyramid::build_from_reverse_z(4, 4, &[0.5_f32; 16]);

    let mut hud = UiTree::new(1.25);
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
            visible_meshlets: clusters.len() as u32,
            culled_meshlets: 0,
            aliased_vram_saved_bytes: 21 * 1024 * 1024,
            active_audio_voices: 1,
            hot_reload_count: 0,
        },
        3840.0,
        2160.0,
        1.0,
    );
    (
        clusters.len(),
        hud.export_accessibility_tree().len() + diag.quad_count,
    )
}

fn seed_bastion_world_and_scene() -> (World, Entity, DeterministicSchedule) {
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

    let mut citadel = Scene::new(SceneId(1), "Obsidian Citadel", "scenes/citadel.mrk");
    let courtyard = citadel
        .add_child_node(
            0,
            "CourtyardSector",
            Transform::from_xyz(0.0, 0.0, -8.0),
            None,
        )
        .expect("root node exists");
    citadel
        .add_child_node(
            courtyard,
            "PlayerSpawnAnchor",
            Transform::from_xyz(0.0, 2.0, 8.0),
            Some(player_entity),
        )
        .expect("courtyard node exists");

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

fn seed_bastion_physics() -> (JoltWorld, BodyHandle) {
    let mut jolt = JoltWorld::new();
    jolt.add_body(RigidBodyDesc {
        position: Vec3::new(0.0, -1.0, 0.0),
        velocity: Vec3::ZERO,
        half_extents: Vec3::new(50.0, 1.0, 50.0),
        inv_mass: 0.0,
        restitution: 0.1,
        friction: 0.8,
    });
    let crate_body = jolt.add_body(RigidBodyDesc {
        position: Vec3::new(0.0, 5.0, -4.0),
        velocity: Vec3::new(1.5, 0.0, 0.0),
        half_extents: Vec3::new(0.6, 0.6, 0.6),
        inv_mass: 0.2,
        restitution: 0.25,
        friction: 0.65,
    });
    (jolt, crate_body)
}

fn update_bastion_spatial_audio(
    jolt: &JoltWorld,
    crate_body: BodyHandle,
    player_pos: Vec3,
    audio_mixer: &mut SpatialAudioMixer,
) {
    if let Some(crate_state) = jolt.body(crate_body) {
        let (azimuth_deg, _atten) =
            spatialize_emitter_3d(player_pos, Vec3::X, crate_state.position, 0.08);
        audio_mixer.panner.set_azimuth(azimuth_deg);
        let ray_dir = crate_state.position - player_pos;
        let occluded = jolt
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

/// Executes `ticks` deterministic frames of the Bastion vertical slice.
///
/// # Panics
/// Panics if device texture allocation, script setup, or command submission fails.
#[must_use]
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
    let (cooked_meshlets, a11y_ui_nodes) = cook_procedural_bastion_pillar_and_hud();
    let (mut world, player_entity, mut schedule) = seed_bastion_world_and_scene();
    let (mut jolt, crate_body) = seed_bastion_physics();
    let controller = CharacterController::default();

    let mut luau_vm = init_director_vm(&mut world, &action_map.sample_frame(&raw_input, 0));

    let mut audio_mixer = SpatialAudioMixer::new(DEFAULT_SAMPLE_RATE, 4_200.0, -18.0, 0.32, -4.5);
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

    let mut extract_packet = RenderExtractPacket::default();
    let mut replay = ReplayLog::new(0x4D4F_4E4F);
    let dt = clock.dt_seconds();
    let mut last_combined_digest = 0u64;
    let mut last_fence = 0u64;

    for tick in 0..ticks {
        platform.poll_os_input(&mut raw_input, tick);
        let input_frame = action_map.sample_frame_stateful(&raw_input, tick);

        if let Some(vel) = world.velocities.get_mut_tracked(player_entity, tick) {
            vel.linear.z = -input_frame.axis_f32(ACTION_MOVE_FORWARD) * 5.0;
            vel.linear.x = input_frame.axis_f32(ACTION_STRAFE) * 4.0;
            if input_frame.just_pressed(ACTION_JUMP) {
                vel.linear.y = 4.5;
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
        let jolt_step = jolt.step_deterministic(dt);

        // Evaluate kinematic character ground check & analytical foot IK target.
        let player_pos = world
            .entity(player_entity)
            .map_or(Vec3::ZERO, monorok_ecs::EntityView::position);
        let move_probe = controller.move_and_slide(&jolt, player_pos, Vec3::new(0.0, -0.05, 0.0));
        let (_knee, foot_ik) = solve_two_bone_ik_positions(
            move_probe.new_position,
            0.45,
            0.45,
            Vec3::new(player_pos.x, 0.0, player_pos.z),
            player_pos + Vec3::NEG_Z,
        );

        update_bastion_spatial_audio(&jolt, crate_body, player_pos, &mut audio_mixer);
        audio_mixer.process_mono_to_stereo(&mono_block, &mut stereo_block);
        extract_packet.extract_from_world(&world, clock.alpha());
        last_fence = frame_graph
            .execute(&mut gpu)
            .expect("frame graph submits cleanly");
        clock.advance_single_tick();

        let mut digest = Fnv64Hasher::new();
        for h in [world.state_hash(), jolt_step.state_hash] {
            digest.write_u64(h);
        }
        digest.write_vec3(foot_ik);
        last_combined_digest = digest.finish();
        replay.record_frame(input_frame, last_combined_digest);
    }

    BastionRunSummary {
        ticks_executed: clock.tick,
        gpu_fence_value: last_fence,
        compiled_barriers: fg_report.total_barriers,
        aliased_vram_saved_bytes,
        cooked_meshlets,
        a11y_ui_nodes,
        sun_illuminance_lux: env.sun_illuminance_lux as u32,
        final_combined_digest: last_combined_digest,
        replay_session_digest: replay.session_digest(),
    }
}

struct InteractiveBastionWindow {
    hero: monorok_ecs::Entity,
}

impl Game for InteractiveBastionWindow {
    fn setup(ctx: &mut EngineContext) -> Self {
        Self {
            hero: ctx.spawn_lit_mesh(Vec3::new(0.0, 1.5, -5.0), 101),
        }
    }

    fn fixed_update(&mut self, ctx: &mut EngineContext, dt: f32) {
        let dx = ctx.axis(ActionId(1)) * 5.0 * dt;
        let dz = -ctx.axis(ActionId(2)) * 5.0 * dt;
        ctx.translate(self.hero, Vec3::new(dx, 0.0, dz));
    }
}

fn main() {
    if std::env::args().any(|arg| arg == "--window") {
        let summary = Engine::default()
            .with_title("Bastion — Monorok Live Vulkan 1.3 Desktop")
            .run_windowed::<InteractiveBastionWindow>(true, None)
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

    let hw_probe = Vulkan13Device::new_hardware_or_headless(false);
    println!("Monorok Engine — game-bastion vertical slice verified");
    println!(
        "  Backend adapter       : {} (live_hw={})",
        hw_probe.adapter_name(),
        hw_probe.is_hardware_backed()
    );
    println!(
        "  Ticks simulated       : {} (60 Hz fixed clock + Luau director)",
        run_a.ticks_executed
    );
    println!(
        "  Cooked .mrk / UI A11y : {} meshlet(s) · {} semantic UI node(s)",
        run_a.cooked_meshlets, run_a.a11y_ui_nodes
    );
    println!("  Compiled RHI barriers : {}", run_a.compiled_barriers);
    println!(
        "  Aliased VRAM saved    : {} MiB",
        run_a.aliased_vram_saved_bytes / (1024 * 1024)
    );
    println!("  Timeline semaphore    : {}", run_a.gpu_fence_value);
    println!(
        "  World + Jolt FNV-1a   : 0x{:016X}",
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
        assert!(first.a11y_ui_nodes >= 2);
    }
}
