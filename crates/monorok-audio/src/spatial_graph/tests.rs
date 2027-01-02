use super::*;
use crate::AcousticMaterial;

#[test]
fn dynamic_listener_room_probe_scales_slapback_and_sabine_rt60() {
    let narrow_stone_tunnel = ListenerRoomProbe {
        wall_distances_m: [1.6, 1.6, 2.0, 1.6, 12.0, 12.0],
        wall_materials: [AcousticMaterial::Stone; 6],
    };
    let open_snow_field = ListenerRoomProbe {
        wall_distances_m: [
            f32::INFINITY,
            f32::INFINITY,
            f32::INFINITY,
            1.6,
            f32::INFINITY,
            f32::INFINITY,
        ],
        wall_materials: [AcousticMaterial::Snow; 6],
    };

    let tun = evaluate_listener_room_acoustics(&narrow_stone_tunnel);
    let out = evaluate_listener_room_acoustics(&open_snow_field);

    assert!(tun.slapback_mix > out.slapback_mix * 2.5);
    assert!(tun.reverb_wet > out.reverb_wet * 2.0);
    assert!(tun.estimated_rt60_sec > 0.6);
    assert!((tun.tap_left_sec - (3.2 / SPEED_OF_SOUND_MPS)).abs() < 1e-3);
}

#[test]
fn speed_of_sound_spawn_delay_holds_silence_until_wavefront_arrival() {
    let mut graph = SpatialAudioGraph::new(48_000.0);
    let impulse = vec![0.9_f32; 64];
    let clips = [impulse.as_slice()];

    // 10 ms arrival delay at 48 kHz = 480 silent frames before transient arrives!
    graph.spawn_voice(SpatialVoiceDesc {
        clip_id: 0,
        bus: AudioBus::Sfx,
        gain_db: 0.0,
        spatialized: false,
        looping: false,
        reverb_send: 0.0,
        spawn_delay_ms: 10.0,
        ..SpatialVoiceDesc::default()
    });

    let mut early = vec![0.0_f32; 400 * 2];
    graph.render_stereo_block(&clips, &mut early);
    let early_peak = early.iter().fold(0.0_f32, |m, &s| m.max(s.abs()));
    assert!(early_peak < 1e-6, "early_peak={early_peak}");

    let mut arrived = vec![0.0_f32; 200 * 2];
    graph.render_stereo_block(&clips, &mut arrived);
    let arrived_peak = arrived.iter().fold(0.0_f32, |m, &s| m.max(s.abs()));
    assert!(arrived_peak > 0.05, "arrived_peak={arrived_peak}");
}

#[test]
fn substance_modal_impact_and_wave_probe_room_acoustics_couple_physically() {
    let steel_pcm = synthesize_substance_impact_pcm(
        &monorok_core::PhysicalSubstance::STRUCTURAL_STEEL,
        0.45,
        12.0,
        48_000.0,
    );
    let snow_pcm = synthesize_substance_impact_pcm(
        &monorok_core::PhysicalSubstance::FRESH_SNOW,
        0.45,
        12.0,
        48_000.0,
    );
    // Low-loss steel (`tan_delta = 0.0012`) rings far longer than high-loss snow (`tan_delta = 0.62`)!
    assert!(steel_pcm.len() > snow_pcm.len() * 3);

    let vault_q = monorok_rhi::GpuWaveProbeQuery::unified(
        Vec3::ZERO,
        Vec3::NEG_Z,
        8.0,
        Vec3::Y,
        80_000.0,
        12_000.0,
        0.06,
        0.5,
        30.0,
    );
    // Enclosed 4 m radius spherical stone chamber CPU fallback wave probe:
    let vault_wave = monorok_rhi::evaluate_wave_probe_cpu(&vault_q, |o, d, max_d| {
        let b = o.dot(d);
        let c = o.length_sq() - 16.0;
        let disc = b * b - c;
        if disc <= 0.0 {
            return None;
        }
        let t = -b + disc.sqrt();
        (t > 0.01 && t <= max_d).then(|| (t, -(o + d * t).normalize_or_zero()))
    });
    let room = DynamicRoomAcoustics::from_wave_probe_result(&vault_wave);
    assert!(room.estimated_rt60_sec > 0.45);
    assert!(room.reverb_wet > 0.20);
    assert!((vault_wave.radar_nearest_distance_m() - 4.0).abs() < 0.15);
}

#[test]
fn muted_bus_does_not_leak_wet_reverb_into_master() {
    let mut graph = SpatialAudioGraph::new(48_000.0);
    graph.reverb.set_room_params(0.95, 0.90);
    graph.slapback.mix = 0.75;
    graph.set_bus_gain_db(AudioBus::Sfx, -100.0);

    let loud_tone: Vec<f32> = (0..2048)
        .map(|i| (std::f32::consts::TAU * 440.0 * (i as f32) / 48_000.0).sin())
        .collect();
    let clips = [loud_tone.as_slice()];

    let slot = graph.spawn_voice(SpatialVoiceDesc {
        clip_id: 0,
        bus: AudioBus::Sfx,
        gain_db: 0.0,
        reverb_send: 1.0,
        spatialized: false,
        looping: true,
        ..SpatialVoiceDesc::default()
    });
    assert!(slot.is_some());

    let mut out = vec![0.0_f32; 2048 * 2];
    graph.render_stereo_block(&clips, &mut out);
    let peak = out.iter().fold(0.0_f32, |m, &s| m.max(s.abs()));
    assert!(
        peak < 1.0e-5,
        "muted SFX bus leaked reverb/dry signal into master: peak={peak}"
    );
}

#[test]
fn equal_priority_voice_stealing_and_declick_fadeout_work() {
    let mut graph = SpatialAudioGraph::new(48_000.0);
    let tone = vec![0.6_f32; 2048];
    let clips = [tone.as_slice()];

    // Fill all 32 slots with equal-priority (10) SFX; slot 7 is quietest (-24 dB).
    for i in 0..MAX_HARDWARE_VOICES {
        let slot = graph.spawn_voice(SpatialVoiceDesc {
            clip_id: 0,
            bus: AudioBus::Sfx,
            gain_db: if i == 7 { -24.0 } else { -3.0 },
            spatialized: false,
            looping: true,
            reverb_send: 0.0,
            priority: 10,
            ..SpatialVoiceDesc::default()
        });
        assert_eq!(slot, Some(i));
    }
    assert_eq!(graph.active_voice_count(), MAX_HARDWARE_VOICES);

    // Render a block so voices are actively outputting audio before stealing.
    let mut warmup = vec![0.0_f32; 512 * 2];
    graph.render_stereo_block(&clips, &mut warmup);

    // Equal-priority (10) voice must steal the quietest equal-priority voice (slot 7)!
    let stolen = graph.spawn_voice(SpatialVoiceDesc {
        clip_id: 0,
        bus: AudioBus::Sfx,
        gain_db: -3.0,
        spatialized: false,
        looping: true,
        reverb_send: 0.0,
        priority: 10,
        ..SpatialVoiceDesc::default()
    });
    assert_eq!(stolen, Some(7));
    assert_eq!(graph.stolen_voice_count(), 1);

    // Now all 32 voices have equal priority (10) and equal audibility (-3 dB): next equal-priority
    // spawn steals the oldest (slot 0), while strictly lower priority (5) is rejected.
    let oldest_stolen = graph.spawn_voice(SpatialVoiceDesc {
        clip_id: 0,
        bus: AudioBus::Sfx,
        gain_db: -3.0,
        spatialized: false,
        looping: true,
        reverb_send: 0.0,
        priority: 10,
        ..SpatialVoiceDesc::default()
    });
    assert_eq!(oldest_stolen, Some(0));
    assert_eq!(graph.stolen_voice_count(), 2);

    let rejected = graph.spawn_voice(SpatialVoiceDesc {
        clip_id: 0,
        bus: AudioBus::Sfx,
        gain_db: 0.0,
        spatialized: false,
        looping: true,
        reverb_send: 0.0,
        priority: 5,
        ..SpatialVoiceDesc::default()
    });
    assert_eq!(rejected, None);

    // Verify `stop_voice` applies a smooth ~3 ms fade-out de-click envelope before silencing.
    let mut fade_graph = SpatialAudioGraph::new(48_000.0);
    fade_graph.reverb.set_room_params(0.0, 0.0);
    fade_graph.slapback.mix = 0.0;
    let dc = vec![0.5_f32; 2048];
    let dc_clips = [dc.as_slice()];
    let s = fade_graph
        .spawn_voice(SpatialVoiceDesc {
            clip_id: 0,
            bus: AudioBus::Sfx,
            gain_db: 0.0,
            spatialized: false,
            looping: true,
            reverb_send: 0.0,
            ..SpatialVoiceDesc::default()
        })
        .unwrap();
    let mut steady = vec![0.0_f32; 1024 * 2];
    fade_graph.render_stereo_block(&dc_clips, &mut steady);
    let pre_stop = steady[steady.len() - 2];
    assert!(pre_stop > 0.25);

    fade_graph.stop_voice(s);
    assert!(!fade_graph.is_voice_active(s));
    let mut tail = vec![0.0_f32; 512 * 2];
    fade_graph.render_stereo_block(&dc_clips, &mut tail);
    // After 64 frames lookahead + 144 frames fade-out (~208 frames), output decays smoothly to 0.
    let mid_fade = tail[110 * 2].abs();
    let post_fade = tail[300 * 2].abs();
    assert!(
        mid_fade > 0.02 && mid_fade < pre_stop,
        "mid_fade={mid_fade}"
    );
    assert!(post_fade < 1.0e-5, "post_fade={post_fade}");
}

#[test]
fn lookahead_limiter_uses_delay_ring_and_bounds_hot_transients() {
    let mut lim = LookaheadTruePeakLimiter::new(48_000.0, -0.3, 60.0);
    let ceiling = db_to_linear(-0.3);
    let mut block = vec![0.0_f32; 256 * 2];
    // Place a loud 4.0 impulse at frame 10; with 64-frame lookahead it emerges at frame 74.
    block[10 * 2] = 4.0;
    block[10 * 2 + 1] = -4.0;
    lim.limit_block_in_place(&mut block);

    // Before frame 64, the impulse is still inside the lookahead ring.
    assert!(block[10 * 2].abs() < 1.0e-6);
    // At frame 74 (`10 + 64`), the delayed impulse exits cleanly limited at <= ceiling.
    assert!(block[74 * 2] > 0.5 && block[74 * 2] <= ceiling + 1.0e-4);
    let max_peak = block.iter().fold(0.0_f32, |m, &s| m.max(s.abs()));
    assert!(max_peak <= ceiling + 1.0e-4, "max_peak={max_peak}");
}
