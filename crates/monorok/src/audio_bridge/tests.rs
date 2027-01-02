use super::*;
use monorok_ecs::{AudioEmitter, Transform, Velocity, World};
use monorok_platform::SpscSampleRing;

#[test]
fn live_audio_bridge_spatializes_ecs_emitters_crossfades_music_and_mixes_sfx() {
    let mut world = World::new();
    #[cfg(feature = "physics")]
    {
        let mut physics = monorok_physics::PhysicsWorld::new();
        let _wall = physics.add_body(monorok_physics::RigidBodyDesc {
            position: Vec3::new(0.0, 1.5, -3.0),
            velocity: Vec3::ZERO,
            half_extents: Vec3::new(4.0, 4.0, 0.3),
            inv_mass: 0.0,
            restitution: 0.1,
            friction: 0.8,
        });
        world.insert_resource(physics);
    }

    let mut bridge = LiveAudioBridge::default();
    assert_eq!(bridge.clip_count(), usize::from(BUILTIN_AUDIO_CLIP_COUNT));
    let custom_clip = bridge.register_mono_clip(vec![0.4_f32; 2048]);
    bridge.reverb_zones.push(ReverbZone3D {
        center: Vec3::new(0.0, 1.5, 5.0),
        half_extents: Vec3::splat(3.0),
        blend_margin_m: 1.0,
        wet_mix: 0.72,
        feedback: 0.88,
        priority: 2,
    });
    bridge.queue_loop_cmd(LoopStreamCmd::Play {
        bus: AudioBus::Music,
        clip: AudioClipId::WARM_PAD_LOOP,
        target_gain_db: -4.0,
        crossfade_sec: 0.0,
    });
    bridge.queue_one_shot(OneShotAudioCmd {
        clip: custom_clip,
        bus: AudioBus::Sfx,
        gain_db: -2.0,
        pitch: 1.15,
        spatial_3d: Some((Vec3::new(2.0, 1.5, 2.0), Vec3::ZERO)),
    });

    let drone = world.spawn();
    world
        .transforms
        .insert(drone, Transform::from_xyz(0.0, 1.5, -6.0));
    world
        .velocities
        .insert(drone, Velocity::from_linear(Vec3::new(0.0, 0.0, 35.0)));
    world.audio_emitters.insert(
        drone,
        AudioEmitter {
            bus_id: 4,
            gain_db: -3.0,
            occluded: false,
            attenuation: 0.05,
        },
    );
    world.insert_custom(drone, AudioClipBinding(custom_clip));

    let ring = SpscSampleRing::with_power_of_two_capacity(8192);
    let pushed = bridge.step_and_push_to_ring(
        &mut world,
        Vec3::new(0.0, 1.5, 5.0),
        Vec3::ZERO,
        1.0 / 60.0,
        &ring,
    );
    assert_eq!(pushed, 1600);
    assert_eq!(bridge.active_loop_stream_count(), 1);
    assert!(bridge.graph.active_voice_count() >= 3);
    assert!((bridge.graph.reverb.wet_mix - 0.72).abs() < 1e-4);

    bridge.queue_loop_cmd(LoopStreamCmd::Play {
        bus: AudioBus::Music,
        clip: custom_clip,
        target_gain_db: -3.0,
        crossfade_sec: 0.04,
    });
    for _ in 0..4 {
        let mut drain_buf = [0.0_f32; 1600];
        let _ = ring.pop_samples_or_silence(&mut drain_buf);
        let _ = bridge.step_and_push_to_ring(
            &mut world,
            Vec3::new(0.0, 1.5, 5.0),
            Vec3::ZERO,
            0.02,
            &ring,
        );
    }
    assert_eq!(bridge.active_loop_stream_count(), 1);
    verify_stereo_loop_and_mono_replacement(&mut world, &ring);
}

fn verify_stereo_loop_and_mono_replacement(world: &mut World, ring: &SpscSampleRing) {
    // Verify stereo 2D loop registration and in-place mono replacement via AudioHostQueue.
    let mut fresh_bridge = LiveAudioBridge::default();
    let mut queue = AudioHostQueue::new();
    let mono_id = queue.register_pcm_48k(vec![0.2; 1024]);
    let stereo_id =
        queue.register_stereo_pcm_48k(vec![0.25, -0.25, 0.25, -0.25, 0.25, -0.25, 0.25, -0.25]);
    queue.replace_pcm_48k(mono_id, vec![0.1; 1024]);
    queue.play_voice_2d(mono_id, -6.0);
    queue.play_music_loop(stereo_id, -3.0, 0.0);
    queue.flush_into(&mut fresh_bridge);
    let mut drain_buf = vec![0.0_f32; 8192];
    let _ = ring.pop_samples_or_silence(&mut drain_buf);
    let _ = fresh_bridge.step_and_push_to_ring(
        world,
        Vec3::new(0.0, 1.5, 5.0),
        Vec3::ZERO,
        1.0 / 60.0,
        ring,
    );
    assert!(fresh_bridge
        .active_stereo_loops
        .iter()
        .any(|v| v.clip == stereo_id));
    assert_eq!(fresh_bridge.active_loop_stream_count(), 1);

    // Adding a mono ambient loop increments total active loop count to 2 (1 mono + 1 stereo).
    fresh_bridge.queue_loop_cmd(LoopStreamCmd::Play {
        bus: AudioBus::Ambient,
        clip: AudioClipId::WARM_PAD_LOOP,
        target_gain_db: -6.0,
        crossfade_sec: 0.0,
    });
    let _ = ring.pop_samples_or_silence(&mut drain_buf);
    let _ = fresh_bridge.step_and_push_to_ring(
        world,
        Vec3::new(0.0, 1.5, 5.0),
        Vec3::ZERO,
        1.0 / 60.0,
        ring,
    );
    assert_eq!(fresh_bridge.active_loop_stream_count(), 2);

    // Loud stereo loop is true-peak limited to <= -0.3 dBFS ceiling (~0.966) rather than hard-clipped at 1.0.
    let mut lim_bridge = LiveAudioBridge::default();
    let hot_stereo = lim_bridge.register_stereo_clip(vec![1.8, -1.8, 1.8, -1.8]);
    lim_bridge.queue_loop_cmd(LoopStreamCmd::Play {
        bus: AudioBus::Music,
        clip: hot_stereo,
        target_gain_db: 0.0,
        crossfade_sec: 0.0,
    });
    let _ = ring.pop_samples_or_silence(&mut drain_buf);
    let pushed = lim_bridge.step_and_push_to_ring(
        world,
        Vec3::new(0.0, 1.5, 5.0),
        Vec3::ZERO,
        1.0 / 60.0,
        ring,
    );
    assert_eq!(lim_bridge.active_loop_stream_count(), 1);
    let mut out_samples = vec![0.0_f32; pushed];
    let _ = ring.pop_samples_or_silence(&mut out_samples);
    let max_abs = out_samples.iter().fold(0.0_f32, |acc, &s| acc.max(s.abs()));
    assert!(
        max_abs > 0.5 && max_abs <= 0.97,
        "expected stereo loop to be true-peak limited <= 0.97, got {max_abs}"
    );
}

#[test]
fn lock_free_audio_cmd_ring_transfers_all_commands_fifo_under_concurrent_producer_and_mixer() {
    use std::sync::atomic::AtomicBool;
    use std::sync::Arc;

    const TOTAL: u64 = 10_000;

    // 1. High-throughput FIFO stress test on bounded power-of-2 ring across 2 threads.
    let ring_u64 = Arc::new(AudioCmdRing::<u64>::with_power_of_two_capacity(64));
    assert_eq!(ring_u64.capacity(), 64);
    let prod_ring = Arc::clone(&ring_u64);
    let cons_ring = Arc::clone(&ring_u64);

    let producer = std::thread::spawn(move || {
        for seq in 0..TOTAL {
            while prod_ring.try_push(seq).is_err() {
                std::thread::yield_now();
            }
        }
    });
    let consumer = std::thread::spawn(move || {
        let mut expected = 0u64;
        while expected < TOTAL {
            if let Some(v) = cons_ring.try_pop() {
                assert_eq!(v, expected, "FIFO order violated in AudioCmdRing");
                expected += 1;
            } else {
                std::thread::yield_now();
            }
        }
    });
    producer.join().expect("producer joined");
    consumer.join().expect("consumer joined");
    assert!(ring_u64.is_empty());

    // 2. Concurrent AudioScenePlanner (main thread) -> AudioCmdRing -> LiveAudioBridge (mixer thread).
    let cmd_ring = Arc::new(AudioCmdRing::<AudioMixerCommand>::with_power_of_two_capacity(1024));
    let sample_ring = Arc::new(SpscSampleRing::with_power_of_two_capacity(32_768));
    let done = Arc::new(AtomicBool::new(false));

    let mixer_cmds = Arc::clone(&cmd_ring);
    let mixer_samples = Arc::clone(&sample_ring);
    let mixer_done = Arc::clone(&done);
    let mixer = std::thread::spawn(move || {
        let mut bridge = LiveAudioBridge::default();
        let mut drained_total = 0usize;
        while !mixer_done.load(Ordering::Acquire) || !mixer_cmds.is_empty() {
            drained_total += bridge.drain_command_ring(&mixer_cmds);
            let _ = bridge.mix_cushion_to_ring(&mixer_samples, 1_024);
            std::thread::yield_now();
        }
        drained_total += bridge.drain_command_ring(&mixer_cmds);
        (
            drained_total,
            bridge.total_samples_pushed(),
            bridge.graph.active_voice_count(),
        )
    });

    let mut world = World::new();
    let emitter = world.spawn();
    world
        .transforms
        .insert(emitter, Transform::from_xyz(3.0, 1.5, -2.0));
    world.audio_emitters.insert(
        emitter,
        AudioEmitter {
            bus_id: 2,
            gain_db: -3.0,
            occluded: false,
            attenuation: 0.05,
        },
    );
    let mut queue = AudioHostQueue::new();
    let mut planner = AudioScenePlanner::new();
    for frame in 0..30 {
        queue.play_sfx_3d(
            AudioClipId::CHIME_PING,
            Vec3::new((frame as f32) * 0.2, 1.5, -4.0),
            Vec3::ZERO,
            -4.0,
        );
        queue.flush_into_planner_and_ring(&mut planner, &cmd_ring);
        planner.plan_world_frame(
            &mut world,
            Vec3::new(0.0, 1.5, 4.0 - (frame as f32) * 0.05),
            Vec3::ZERO,
            1.0 / 60.0,
            &cmd_ring,
        );
        // Drain audio samples like WASAPI so the mixer keeps mixing.
        let mut drain = [0.0f32; 512];
        let _ = sample_ring.pop_samples_or_silence(&mut drain);
    }
    done.store(true, Ordering::Release);

    let (drained, samples_pushed, active_voices) = mixer.join().expect("mixer joined");
    assert!(
        drained >= 30 * 4,
        "expected >= 120 audio commands drained without drops, got {drained}"
    );
    assert!(samples_pushed >= 1_024, "expected mixer output samples");
    assert!(active_voices >= 1, "expected live emitter voice active");
}
