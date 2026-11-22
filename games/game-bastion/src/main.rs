#![forbid(unsafe_code)]
//! `game-bastion`: Reference vertical-slice desktop executable built in 100% Safe Rust
//! atop the Monorok Engine (`monorok-ecs`, `monorok-scene`, `monorok-input`,
//! `monorok-jolt`, `monorok-audio`, `monorok-render`, and `monorok-replay`).

use monorok_audio::{SpatialAudioMixer, DEFAULT_SAMPLE_RATE};
use monorok_core::{FixedClock, Fnv64Hasher, Vec3};
use monorok_ecs::{
    AcousticOcclusionSystem, AudioEmitter, DeterministicSchedule, PhysicsBody,
    PhysicsIntegrationSystem, RenderCullAndSortSystem, Renderable, RigidBodyMode, Transform,
    Velocity, World,
};
use monorok_input::{
    ActionId, ActionKind, ActionMap, GamepadAxis, InputSource, KeyCode, MouseButton, RawInputState,
};
use monorok_jolt::{JoltWorld, RigidBodyDesc};
use monorok_platform::{AudioStreamConfig, DesktopPlatform, WindowConfig};
use monorok_render::FrameGraph;
use monorok_replay::ReplayLog;
use monorok_rhi::GraphicsDevice;
use monorok_rhi_vk::Vulkan13Device;
use monorok_scene::{Scene, SceneId, SceneManager};

const ACTION_MOVE_FORWARD: ActionId = ActionId(1);
const ACTION_STRAFE: ActionId = ActionId(2);
const ACTION_JUMP: ActionId = ActionId(3);
const ACTION_PRIMARY_STRIKE: ActionId = ActionId(4);

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BastionRunSummary {
    pub ticks_executed: u64,
    pub gpu_fence_value: u64,
    pub compiled_barriers: usize,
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

    map.register_action(ACTION_PRIMARY_STRIKE, "PrimaryStrike", ActionKind::Digital, 0.10);
    map.bind(
        ACTION_PRIMARY_STRIKE,
        InputSource::MouseButton(MouseButton::Left),
        1.0,
    );
    map
}

pub fn run_bastion_vertical_slice(ticks: u64) -> BastionRunSummary {
    let mut clock = FixedClock::new(FixedClock::HZ_60_NANOS);
    let mut platform = DesktopPlatform::new(
        WindowConfig {
            title: "Bastion — Monorok Desktop Reference".to_string(),
            width: 3840,
            height: 2160,
            hdr_scrgb: true,
        },
        AudioStreamConfig::default(),
    );
    let action_map = configure_action_map();
    let mut raw_input = RawInputState::new();

    // 1. Seed ECS World & Scene Hierarchy
    let mut world = World::new();
    let player_entity = world.spawn();
    world.transforms.insert(
        player_entity,
        Transform {
            position: Vec3::new(0.0, 2.0, 0.0),
            rotation_y: 0.0,
            scale: 1.0,
        },
    );
    world.velocities.insert(
        player_entity,
        Velocity {
            linear: Vec3::ZERO,
        },
    );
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
            Transform {
                position: Vec3::new(0.0, 0.0, -8.0),
                rotation_y: 0.0,
                scale: 1.0,
            },
            None,
        )
        .expect("root node exists");
    citadel
        .add_child_node(
            courtyard,
            "PlayerSpawnAnchor",
            Transform {
                position: Vec3::new(0.0, 2.0, 8.0),
                rotation_y: 0.0,
                scale: 1.0,
            },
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
        .add_system(PhysicsIntegrationSystem)
        .add_system(AcousticOcclusionSystem::default())
        .add_system(RenderCullAndSortSystem::default());

    // 2. Seed Safe Rust Jolt Physics World
    let mut jolt = JoltWorld::new();
    jolt.add_body(RigidBodyDesc {
        position: Vec3::new(0.0, -1.0, 0.0),
        velocity: Vec3::ZERO,
        half_extents: Vec3::new(50.0, 1.0, 50.0),
        inv_mass: 0.0,
        restitution: 0.1,
        friction: 0.8,
    });
    jolt.add_body(RigidBodyDesc {
        position: Vec3::new(0.0, 5.0, -4.0),
        velocity: Vec3::ZERO,
        half_extents: Vec3::new(0.6, 0.6, 0.6),
        inv_mass: 0.2,
        restitution: 0.25,
        friction: 0.65,
    });

    // 3. Initialize In-House Spatial Audio DSP & AAAA Vulkan 1.3 FrameGraph
    let mut audio_mixer =
        SpatialAudioMixer::new(DEFAULT_SAMPLE_RATE, 4_200.0, -18.0, 0.32, -4.5);
    let mono_block = [0.25f32; 128];
    let mut stereo_block = [0.0f32; 256];

    let mut gpu = Vulkan13Device::new("Vulkan 1.3 Desktop Reference Adapter");
    let frame_graph = FrameGraph::build_aaaa_pipeline(&mut gpu, 3840, 2160, 2_048)
        .expect("AAAA frame graph allocates textures");
    let compiled_barriers: usize = frame_graph
        .compile()
        .iter()
        .map(|p| p.barriers.len())
        .sum();

    let mut replay = ReplayLog::new(0x4D4F_4E4F);
    let dt = clock.dt_seconds();
    let mut last_combined_digest = 0u64;
    let mut last_fence = 0u64;

    for tick in 0..ticks {
        platform.poll_os_input(&mut raw_input, tick);
        let input_frame = action_map.sample_frame(&raw_input, tick);

        // Apply deterministic quantized player input to ECS velocity
        if let Some(vel) = world.velocities.get_mut(player_entity) {
            vel.linear.z = -input_frame.axis_f32(ACTION_MOVE_FORWARD) * 5.0;
            vel.linear.x = input_frame.axis_f32(ACTION_STRAFE) * 4.0;
            if input_frame.is_pressed(ACTION_JUMP) {
                vel.linear.y = 4.5;
            }
        }

        schedule.step(&mut world, dt);
        let jolt_step = jolt.step_deterministic(dt);
        audio_mixer.process_mono_to_stereo(&mono_block, &mut stereo_block);
        last_fence = frame_graph
            .execute(&mut gpu)
            .expect("frame graph submits cleanly");
        clock.advance_single_tick();

        let mut digest = Fnv64Hasher::new();
        digest.write_u64(world.state_hash());
        digest.write_u64(jolt_step.state_hash);
        last_combined_digest = digest.finish();

        replay.record_frame(input_frame, last_combined_digest);
    }

    BastionRunSummary {
        ticks_executed: clock.tick,
        gpu_fence_value: last_fence,
        compiled_barriers,
        final_combined_digest: last_combined_digest,
        replay_session_digest: replay.session_digest(),
    }
}

fn main() {
    let run_a = run_bastion_vertical_slice(60);
    let run_b = run_bastion_vertical_slice(60);
    assert_eq!(
        run_a, run_b,
        "Monorok deterministic replay invariant violated"
    );

    println!("Monorok Engine — game-bastion vertical slice verified");
    println!("  Backend adapter       : {}", Vulkan13Device::default().adapter_name());
    println!("  Ticks simulated       : {} (60 Hz fixed clock)", run_a.ticks_executed);
    println!("  Compiled RHI barriers : {}", run_a.compiled_barriers);
    println!("  Timeline semaphore    : {}", run_a.gpu_fence_value);
    println!("  World + Jolt FNV-1a   : 0x{:016X}", run_a.final_combined_digest);
    println!("  Replay session digest : 0x{:016X}", run_a.replay_session_digest);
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
    }
}
