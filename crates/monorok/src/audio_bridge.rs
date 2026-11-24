//! Live ECS-to-WASAPI real-time 3D audio bridge (`AUD-002`..`AUD-006`).
//!
//! Synchronizes `World::audio_emitters` (3D `Transform`, `Velocity` Doppler, custom [`AudioClipBinding`],
//! and optional `JoltWorld` 5-ray stone-wall acoustic obstruction), evaluates overlapping
//! [`ReverbZone3D`] volumes, manages smooth crossfaded looping `Music` and `Ambient` streams,
//! drains `ScriptSfxEvent`s and gameplay one-shot 2D/3D SFX commands, and pushes lock-free stereo
//! blocks into [`monorok_platform::SpscSampleRing`].

use std::collections::BTreeMap;

use monorok_audio::{
    evaluate_reverb_zones, synthesize_builtin_sfx_bank, AcousticPortalGraph, AudioBus,
    AudioListener3d, ReverbZone3D, SpatialAudioGraph, SpatialVoiceDesc,
};
use monorok_core::Vec3;
use monorok_ecs::{Entity, World};
use monorok_platform::SpscSampleRing;

/// Strongly typed handle into [`LiveAudioBridge`]'s runtime PCM clip bank (`AUD-002`, `AUD-004`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct AudioClipId(pub u16);

impl AudioClipId {
    pub const STONE_IMPACT: Self = Self(0);
    pub const CHIME_PING: Self = Self(1);
    pub const WARM_PAD_LOOP: Self = Self(2);
    pub const ALERT_PULSE: Self = Self(3);
}

/// Optional custom ECS component binding a specific [`AudioClipId`] (e.g. a loaded `.wav` or `.ogg`
/// clip) to an entity's `AudioEmitter`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AudioClipBinding(pub AudioClipId);

/// Queued one-shot 2D or 3D spatial sound command triggered from `EngineContext`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OneShotAudioCmd {
    pub clip: AudioClipId,
    pub bus: AudioBus,
    pub gain_db: f32,
    pub pitch: f32,
    pub spatial_3d: Option<(Vec3, Vec3)>,
}

/// Queued looping stream command (`Music` or `Ambient` bus) with smooth crossfade duration (`AUD-002`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum LoopStreamCmd {
    Play {
        bus: AudioBus,
        clip: AudioClipId,
        target_gain_db: f32,
        crossfade_sec: f32,
    },
    Stop {
        bus: AudioBus,
        fade_out_sec: f32,
    },
}

#[derive(Clone, Copy, Debug)]
struct FadingLoopVoice {
    slot: usize,
    bus: AudioBus,
    current_db: f32,
    target_db: f32,
    rate_db_per_sec: f32,
    stop_at_target: bool,
}

fn bus_from_id(bus_id: u16) -> AudioBus {
    match bus_id {
        0 => AudioBus::Master,
        1 => AudioBus::Music,
        3 => AudioBus::Voice,
        4 => AudioBus::Ambient,
        _ => AudioBus::Sfx,
    }
}

/// Bridges `monorok_ecs::World` emitters, custom `.wav`/`.ogg` clips, crossfaded `Music`/`Ambient`
/// loops, `ReverbZone3D`s, `AcousticPortalGraph` tunnel diffraction, and script SFX events into a
/// lock-free WASAPI sample ring.
#[derive(Debug)]
pub struct LiveAudioBridge {
    pub graph: SpatialAudioGraph,
    pub reverb_zones: Vec<ReverbZone3D>,
    pub portal_graph: AcousticPortalGraph,
    pub outdoor_reverb: (f32, f32),
    prev_listener_pos: Option<Vec3>,
    sfx_bank: Vec<Vec<f32>>,
    one_shot_queue: Vec<OneShotAudioCmd>,
    loop_cmd_queue: Vec<LoopStreamCmd>,
    active_loops: Vec<FadingLoopVoice>,
    emitter_slots: BTreeMap<Entity, usize>,
    stereo_scratch: Vec<f32>,
    sample_rate: f32,
    samples_pushed_total: u64,
}

impl Default for LiveAudioBridge {
    fn default() -> Self {
        Self::new(monorok_audio::DEFAULT_SAMPLE_RATE)
    }
}

impl LiveAudioBridge {
    #[must_use]
    pub fn new(sample_rate: f32) -> Self {
        let sr = sample_rate.max(8_000.0);
        Self {
            graph: SpatialAudioGraph::new(sr),
            reverb_zones: Vec::new(),
            portal_graph: AcousticPortalGraph::new(),
            outdoor_reverb: (0.18, 0.65),
            prev_listener_pos: None,
            sfx_bank: synthesize_builtin_sfx_bank(sr),
            one_shot_queue: Vec::new(),
            loop_cmd_queue: Vec::new(),
            active_loops: Vec::new(),
            emitter_slots: BTreeMap::new(),
            stereo_scratch: vec![0.0; 4800 * 2],
            sample_rate: sr,
            samples_pushed_total: 0,
        }
    }

    #[must_use]
    pub const fn sample_rate(&self) -> f32 {
        self.sample_rate
    }

    #[must_use]
    pub fn clip_count(&self) -> usize {
        self.sfx_bank.len()
    }

    #[must_use]
    pub fn active_loop_stream_count(&self) -> usize {
        self.active_loops.len()
    }

    /// Registers a mono 48 kHz PCM buffer into the runtime clip bank and returns its [`AudioClipId`].
    pub fn register_mono_clip(&mut self, mono_pcm: Vec<f32>) -> AudioClipId {
        let id = self.sfx_bank.len().min(usize::from(u16::MAX)) as u16;
        self.sfx_bank.push(mono_pcm);
        AudioClipId(id)
    }

    /// Queues a one-shot 2D or 3D spatial sound effect to be spawned on the next audio step.
    pub fn queue_one_shot(&mut self, cmd: OneShotAudioCmd) {
        self.one_shot_queue.push(cmd);
    }

    /// Queues a crossfaded looping `Music` or `Ambient` stream command (`AUD-002`).
    pub fn queue_loop_cmd(&mut self, cmd: LoopStreamCmd) {
        self.loop_cmd_queue.push(cmd);
    }

    #[must_use]
    pub const fn total_samples_pushed(&self) -> u64 {
        self.samples_pushed_total
    }

    fn process_loop_fades(&mut self, dt_sec: f32) {
        let cmds = std::mem::take(&mut self.loop_cmd_queue);
        for cmd in cmds {
            match cmd {
                LoopStreamCmd::Play {
                    bus,
                    clip,
                    target_gain_db,
                    crossfade_sec,
                } => {
                    let fade = crossfade_sec.max(0.0);
                    // Ramp any currently active non-stopping loop on `bus` down to -60 dB and stop it.
                    for lv in &mut self.active_loops {
                        if lv.bus == bus && !lv.stop_at_target {
                            if fade <= 1e-3 {
                                self.graph.stop_voice(lv.slot);
                                lv.current_db = -60.0;
                                lv.target_db = -60.0;
                                lv.stop_at_target = true;
                            } else {
                                lv.target_db = -60.0;
                                lv.rate_db_per_sec = ((lv.current_db + 60.0).abs() / fade).max(6.0);
                                lv.stop_at_target = true;
                            }
                        }
                    }

                    let start_db = if fade <= 1e-3 { target_gain_db } else { -48.0 };
                    let reverb_send = if bus == AudioBus::Ambient { 0.28 } else { 0.05 };
                    if let Some(slot) = self.graph.spawn_voice(SpatialVoiceDesc {
                        clip_id: clip.0,
                        bus,
                        gain_db: start_db,
                        base_pitch: 1.0,
                        spatialized: false,
                        looping: true,
                        reverb_send,
                        priority: 30,
                        ..SpatialVoiceDesc::default()
                    }) {
                        let rate = if fade <= 1e-3 {
                            1_000.0
                        } else {
                            ((target_gain_db - start_db).abs() / fade).max(6.0)
                        };
                        self.active_loops.push(FadingLoopVoice {
                            slot,
                            bus,
                            current_db: start_db,
                            target_db: target_gain_db,
                            rate_db_per_sec: rate,
                            stop_at_target: false,
                        });
                    }
                }
                LoopStreamCmd::Stop { bus, fade_out_sec } => {
                    let fade = fade_out_sec.max(0.0);
                    for lv in &mut self.active_loops {
                        if lv.bus == bus {
                            if fade <= 1e-3 {
                                self.graph.stop_voice(lv.slot);
                                lv.current_db = -60.0;
                                lv.target_db = -60.0;
                                lv.stop_at_target = true;
                            } else {
                                lv.target_db = -60.0;
                                lv.rate_db_per_sec = ((lv.current_db + 60.0).abs() / fade).max(6.0);
                                lv.stop_at_target = true;
                            }
                        }
                    }
                }
            }
        }

        let step_dt = dt_sec.max(0.0);
        let mut idx = 0usize;
        while idx < self.active_loops.len() {
            let mut remove = !self.graph.is_voice_active(self.active_loops[idx].slot);
            if !remove {
                let lv = &mut self.active_loops[idx];
                let diff = lv.target_db - lv.current_db;
                let max_step = lv.rate_db_per_sec * step_dt;
                if diff.abs() <= max_step {
                    lv.current_db = lv.target_db;
                    if lv.stop_at_target {
                        self.graph.stop_voice(lv.slot);
                        remove = true;
                    } else {
                        self.graph.set_voice_gain_db(lv.slot, lv.current_db);
                    }
                } else {
                    lv.current_db += diff.signum() * max_step;
                    self.graph.set_voice_gain_db(lv.slot, lv.current_db);
                }
            }
            if remove {
                self.active_loops.swap_remove(idx);
            } else {
                idx += 1;
            }
        }
    }

    /// Synchronizes ECS 3D emitters, crossfaded `Music`/`Ambient` loops, `ReverbZone3D`s, one-shot
    /// SFX, and `ScriptSfxEvent`s, mixes one frame's stereo block, and pushes into `ring` (`AUD-005`).
    #[allow(clippy::too_many_lines)]
    pub fn step_and_push_to_ring(
        &mut self,
        world: &mut World,
        camera_eye: Vec3,
        camera_target: Vec3,
        dt_sec: f32,
        ring: &SpscSampleRing,
    ) -> usize {
        let fwd = (camera_target - camera_eye).normalize_or_zero();
        let right = {
            let r = fwd.cross(Vec3::Y).normalize_or_zero();
            if r == Vec3::ZERO {
                Vec3::X
            } else {
                r
            }
        };
        let listener_vel = self.prev_listener_pos.map_or(Vec3::ZERO, |prev| {
            ((camera_eye - prev) / dt_sec.max(1e-3))
                .max(Vec3::splat(-45.0))
                .min(Vec3::splat(45.0))
        });
        self.prev_listener_pos = Some(camera_eye);

        self.graph.set_listener(AudioListener3d {
            position: camera_eye,
            right,
            velocity: listener_vel,
        });

        if self.reverb_zones.is_empty() {
            self.graph
                .reverb
                .set_room_params(self.outdoor_reverb.0, self.outdoor_reverb.1);
            self.graph.slapback.mix = 0.12;
        } else {
            let (wet, fb) = evaluate_reverb_zones(
                &self.reverb_zones,
                camera_eye,
                self.outdoor_reverb.0,
                self.outdoor_reverb.1,
            );
            self.graph.reverb.set_room_params(wet, fb);
            self.graph.slapback.mix = (wet * 0.56).clamp(0.08, 0.52);
        }

        // 0. Advance crossfaded `Music` and `Ambient` looping channels.
        self.process_loop_fades(dt_sec);

        // Retire voices whose ECS `AudioEmitter` entity was despawned (e.g. scene switches!).
        let mut stale_entities = Vec::new();
        for (&ent, &slot) in &self.emitter_slots {
            if world.audio_emitters.get(ent).is_none() {
                self.graph.stop_voice(slot);
                stale_entities.push(ent);
            }
        }
        for ent in stale_entities {
            self.emitter_slots.remove(&ent);
        }

        // 1. Sync persistent ECS `AudioEmitter` components (3D portal diffraction, Doppler, & wall occlusion).
        for (entity, emitter) in world.audio_emitters.iter() {
            let pos = world
                .transforms
                .get(entity)
                .map_or(Vec3::ZERO, |tr| tr.position);
            let vel = world
                .velocities
                .get(entity)
                .map_or(Vec3::ZERO, |v| v.linear);

            #[cfg(feature = "physics")]
            let (apparent_pos, obstruction, cutoff_hz, dry_gain, rev_send) =
                if let Some(jolt) = world.resource::<monorok_physics::JoltWorld>() {
                    let prop =
                        self.portal_graph
                            .solve_propagation(camera_eye, right, pos, |o, d| {
                                let delta = d - o;
                                let dist = delta.length();
                                dist > 0.06 && jolt.cast_ray(o, delta / dist, dist - 0.03).is_some()
                            });
                    let obs = if emitter.occluded {
                        prop.direct_obstruction.max(0.85)
                    } else {
                        prop.direct_obstruction
                    };
                    let fc = if emitter.occluded {
                        prop.lowpass_cutoff_hz.min(600.0)
                    } else {
                        prop.lowpass_cutoff_hz
                    };
                    (
                        prop.apparent_position,
                        obs,
                        fc,
                        prop.dry_transmission_gain,
                        prop.reverb_send,
                    )
                } else {
                    let obs = if emitter.occluded { 0.85 } else { 0.0 };
                    let fc = 18_000.0 * (450.0_f32 / 18_000.0).powf(obs);
                    (pos, obs, fc, 1.0 - obs * 0.55, 0.30)
                };
            #[cfg(not(feature = "physics"))]
            let (apparent_pos, obstruction, cutoff_hz, dry_gain, rev_send) = {
                let obs = if emitter.occluded { 0.85 } else { 0.0 };
                let fc = 18_000.0 * (450.0_f32 / 18_000.0).powf(obs);
                (pos, obs, fc, 1.0 - obs * 0.55, 0.30)
            };

            if let Some(&slot) = self.emitter_slots.get(&entity) {
                self.graph.update_voice_propagation(
                    slot,
                    apparent_pos,
                    vel,
                    obstruction,
                    cutoff_hz,
                    dry_gain,
                    rev_send,
                );
            } else {
                let bus = bus_from_id(emitter.bus_id);
                let default_clip = match bus {
                    AudioBus::Music | AudioBus::Ambient => 2,
                    AudioBus::Voice => 1,
                    AudioBus::Master | AudioBus::Sfx => 0,
                };
                let clip_id = world
                    .get_custom::<AudioClipBinding>(entity)
                    .map_or(default_clip, |b| b.0 .0);
                if let Some(slot) = self.graph.spawn_voice(SpatialVoiceDesc {
                    clip_id,
                    bus,
                    gain_db: emitter.gain_db,
                    base_pitch: 1.0,
                    position: apparent_pos,
                    velocity: vel,
                    falloff_scale: emitter.attenuation.max(0.02),
                    doppler_scale: 1.0,
                    obstruction,
                    reverb_send: rev_send,
                    spatialized: true,
                    looping: true,
                    priority: 16,
                }) {
                    self.graph.update_voice_propagation(
                        slot,
                        apparent_pos,
                        vel,
                        obstruction,
                        cutoff_hz,
                        dry_gain,
                        rev_send,
                    );
                    self.emitter_slots.insert(entity, slot);
                }
            }
        }

        // 2. Drain gameplay one-shot 2D / 3D spatial audio commands (also portal-diffracted!).
        for cmd in self.one_shot_queue.drain(..) {
            match cmd.spatial_3d {
                Some((p, v)) => {
                    #[cfg(feature = "physics")]
                    let (app_pos, obs, fc, dg, rsend) = if let Some(jolt) =
                        world.resource::<monorok_physics::JoltWorld>()
                    {
                        let prop =
                            self.portal_graph
                                .solve_propagation(camera_eye, right, p, |o, d| {
                                    let delta = d - o;
                                    let dist = delta.length();
                                    dist > 0.06
                                        && jolt.cast_ray(o, delta / dist, dist - 0.03).is_some()
                                });
                        (
                            prop.apparent_position,
                            prop.direct_obstruction,
                            prop.lowpass_cutoff_hz,
                            prop.dry_transmission_gain,
                            prop.reverb_send,
                        )
                    } else {
                        (p, 0.0, 18_000.0, 1.0, 0.38)
                    };
                    #[cfg(not(feature = "physics"))]
                    let (app_pos, obs, fc, dg, rsend) = (p, 0.0, 18_000.0, 1.0, 0.38);

                    if let Some(slot) = self.graph.spawn_voice(SpatialVoiceDesc {
                        clip_id: cmd.clip.0,
                        bus: cmd.bus,
                        gain_db: cmd.gain_db,
                        base_pitch: cmd.pitch.clamp(0.25, 4.0),
                        position: app_pos,
                        velocity: v,
                        obstruction: obs,
                        reverb_send: rsend,
                        spatialized: true,
                        looping: false,
                        priority: 22,
                        ..SpatialVoiceDesc::default()
                    }) {
                        self.graph
                            .update_voice_propagation(slot, app_pos, v, obs, fc, dg, rsend);
                    }
                }
                None => {
                    let _ = self.graph.spawn_voice(SpatialVoiceDesc {
                        clip_id: cmd.clip.0,
                        bus: cmd.bus,
                        gain_db: cmd.gain_db,
                        base_pitch: cmd.pitch.clamp(0.25, 4.0),
                        spatialized: false,
                        looping: false,
                        priority: 22,
                        ..SpatialVoiceDesc::default()
                    });
                }
            }
        }

        // 3. Drain one-shot `ScriptSfxEvent`s emitted by Luau / C# scripts (`SCR-002`, `AUD-002`).
        #[cfg(feature = "scripting")]
        if let Some(sfx_events) = world.events.channel_mut::<monorok_script::ScriptSfxEvent>() {
            let pending: Vec<monorok_script::ScriptSfxEvent> = sfx_events.iter().copied().collect();
            sfx_events.clear();
            for ev in pending {
                let bus = bus_from_id(ev.bus_id);
                let clip_id = u16::from(bus == AudioBus::Voice);
                let _ = self.graph.spawn_voice(SpatialVoiceDesc {
                    clip_id,
                    bus,
                    gain_db: ev.gain_db,
                    spatialized: false,
                    looping: false,
                    priority: 24,
                    ..SpatialVoiceDesc::default()
                });
            }
        }

        // 4. Mix stereo render block over all registered clips and push lock-free into `ring`.
        let frames = ((self.sample_rate * dt_sec.clamp(0.002, 0.050)).round() as usize)
            .clamp(64, self.stereo_scratch.len() / 2);
        let sample_len = frames * 2;
        let clip_refs: Vec<&[f32]> = self.sfx_bank.iter().map(Vec::as_slice).collect();
        self.graph
            .render_stereo_block(&clip_refs, &mut self.stereo_scratch[..sample_len]);
        let pushed = ring.push_samples(&self.stereo_scratch[..sample_len]);
        self.samples_pushed_total += pushed as u64;
        pushed
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use monorok_ecs::{AudioEmitter, Transform, Velocity};

    #[test]
    fn live_audio_bridge_spatializes_ecs_emitters_crossfades_music_and_mixes_sfx() {
        let mut world = World::new();
        #[cfg(feature = "physics")]
        {
            let mut jolt = monorok_physics::JoltWorld::new();
            let _wall = jolt.add_body(monorok_physics::RigidBodyDesc {
                position: Vec3::new(0.0, 1.5, -3.0),
                velocity: Vec3::ZERO,
                half_extents: Vec3::new(4.0, 4.0, 0.3),
                inv_mass: 0.0,
                restitution: 0.1,
                friction: 0.8,
            });
            world.insert_resource(jolt);
        }

        let mut bridge = LiveAudioBridge::default();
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

        // Trigger a 0.05s crossfade to `custom_clip`, step past fade duration, and confirm old voice retired!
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
    }
}
