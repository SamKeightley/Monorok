//! Live ECS-to-WASAPI real-time 3D audio bridge (`AUD-002`..`AUD-006`).
//!
//! Synchronizes `World::audio_emitters` (3D `Transform`, `Velocity` Doppler, custom [`AudioClipBinding`],
//! and optional `JoltWorld` 5-ray stone-wall acoustic obstruction), evaluates overlapping
//! [`ReverbZone3D`] volumes, drains `ScriptSfxEvent`s and gameplay one-shot 2D/3D SFX commands,
//! and pushes lock-free stereo blocks into [`monorok_platform::SpscSampleRing`].

use std::collections::BTreeMap;

use monorok_audio::{
    compute_multi_ray_obstruction, evaluate_reverb_zones, synthesize_builtin_sfx_bank, AudioBus,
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

fn bus_from_id(bus_id: u16) -> AudioBus {
    match bus_id {
        0 => AudioBus::Master,
        1 => AudioBus::Music,
        3 => AudioBus::Voice,
        4 => AudioBus::Ambient,
        _ => AudioBus::Sfx,
    }
}

/// Bridges `monorok_ecs::World` emitters, custom `.wav`/`.ogg` clips, `ReverbZone3D`s, and script
/// SFX events into a lock-free WASAPI sample ring.
#[derive(Debug)]
pub struct LiveAudioBridge {
    pub graph: SpatialAudioGraph,
    pub reverb_zones: Vec<ReverbZone3D>,
    pub outdoor_reverb: (f32, f32),
    sfx_bank: Vec<Vec<f32>>,
    one_shot_queue: Vec<OneShotAudioCmd>,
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
            outdoor_reverb: (0.18, 0.65),
            sfx_bank: synthesize_builtin_sfx_bank(sr),
            one_shot_queue: Vec::new(),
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

    #[must_use]
    pub const fn total_samples_pushed(&self) -> u64 {
        self.samples_pushed_total
    }

    /// Synchronizes ECS 3D emitters, `ReverbZone3D`s, one-shot SFX, and `ScriptSfxEvent`s,
    /// mixes one frame's stereo block, and pushes lock-free samples into `ring` (`AUD-005`).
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
        self.graph.set_listener(AudioListener3d {
            position: camera_eye,
            right,
            velocity: Vec3::ZERO,
        });

        if !self.reverb_zones.is_empty() {
            let (wet, fb) = evaluate_reverb_zones(
                &self.reverb_zones,
                camera_eye,
                self.outdoor_reverb.0,
                self.outdoor_reverb.1,
            );
            self.graph.reverb.set_room_params(wet, fb);
        }

        // 1. Sync persistent ECS `AudioEmitter` components (3D position, Doppler velocity, ray occlusion).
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
            let obstruction = if let Some(jolt) = world.resource::<monorok_jolt::JoltWorld>() {
                let (obs, _fc) = compute_multi_ray_obstruction(camera_eye, right, pos, |o, d| {
                    let delta = d - o;
                    let dist = delta.length();
                    dist > 0.05 && jolt.cast_ray(o, delta / dist, dist - 0.02).is_some()
                });
                if emitter.occluded {
                    obs.max(0.85)
                } else {
                    obs
                }
            } else if emitter.occluded {
                0.85
            } else {
                0.0
            };
            #[cfg(not(feature = "physics"))]
            let obstruction = {
                let _ = compute_multi_ray_obstruction;
                if emitter.occluded {
                    0.85
                } else {
                    0.0
                }
            };

            if let Some(&slot) = self.emitter_slots.get(&entity) {
                self.graph
                    .update_voice_kinematics(slot, pos, vel, obstruction);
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
                    position: pos,
                    velocity: vel,
                    falloff_scale: emitter.attenuation.max(0.02),
                    doppler_scale: 1.0,
                    obstruction,
                    reverb_send: 0.30,
                    spatialized: true,
                    looping: true,
                    priority: 16,
                }) {
                    self.emitter_slots.insert(entity, slot);
                }
            }
        }

        // 2. Drain gameplay one-shot 2D / 3D spatial audio commands.
        for cmd in self.one_shot_queue.drain(..) {
            let (spatialized, position, velocity) = match cmd.spatial_3d {
                Some((p, v)) => (true, p, v),
                None => (false, Vec3::ZERO, Vec3::ZERO),
            };
            let _ = self.graph.spawn_voice(SpatialVoiceDesc {
                clip_id: cmd.clip.0,
                bus: cmd.bus,
                gain_db: cmd.gain_db,
                base_pitch: cmd.pitch.clamp(0.25, 4.0),
                position,
                velocity,
                spatialized,
                looping: false,
                priority: 22,
                ..SpatialVoiceDesc::default()
            });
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
    fn live_audio_bridge_spatializes_ecs_emitters_custom_clips_reverb_zones_and_sfx() {
        let mut world = World::new();
        #[cfg(feature = "physics")]
        {
            let mut jolt = monorok_jolt::JoltWorld::new();
            let _wall = jolt.add_body(monorok_jolt::RigidBodyDesc {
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

        #[cfg(feature = "scripting")]
        world.events.send(monorok_script::ScriptSfxEvent {
            bus_id: 2,
            gain_db: -1.0,
        });

        let ring = SpscSampleRing::with_power_of_two_capacity(4096);
        let pushed = bridge.step_and_push_to_ring(
            &mut world,
            Vec3::new(0.0, 1.5, 5.0),
            Vec3::ZERO,
            1.0 / 60.0,
            &ring,
        );
        assert_eq!(pushed, 1600);
        assert!(bridge.graph.active_voice_count() >= 2);
        assert!(bridge.graph.voice_effective_pitch(0).unwrap() > 1.08);
        assert!((bridge.graph.reverb.wet_mix - 0.72).abs() < 1e-4);

        let mut popped = vec![0.0_f32; 1600];
        assert_eq!(ring.pop_samples_or_silence(&mut popped), 1600);
        assert!(popped.iter().any(|&s| s.abs() > 0.005));
    }
}
