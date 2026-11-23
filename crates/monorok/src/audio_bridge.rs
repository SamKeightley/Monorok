//! Live ECS-to-WASAPI real-time 3D audio bridge (`AUD-002`, `AUD-003`, `AUD-005`).
//!
//! Synchronizes `World::audio_emitters` (3D `Transform`, `Velocity` Doppler, and optional
//! `JoltWorld` 5-ray stone-wall acoustic obstruction), drains `ScriptSfxEvent`s, mixes stereo
//! blocks through [`monorok_audio::SpatialAudioGraph`], and pushes lock-free samples into
//! [`monorok_platform::SpscSampleRing`] for real-time `WasapiAudioStream` output.

use std::collections::BTreeMap;

use monorok_audio::{
    compute_multi_ray_obstruction, synthesize_builtin_sfx_bank, AudioBus, AudioListener3d,
    SpatialAudioGraph, SpatialVoiceDesc,
};
use monorok_core::Vec3;
use monorok_ecs::{Entity, World};
use monorok_platform::SpscSampleRing;

fn bus_from_id(bus_id: u16) -> AudioBus {
    match bus_id {
        0 => AudioBus::Master,
        1 => AudioBus::Music,
        3 => AudioBus::Voice,
        4 => AudioBus::Ambient,
        _ => AudioBus::Sfx,
    }
}

/// Bridges `monorok_ecs::World` emitters and script SFX events into a lock-free WASAPI sample ring.
#[derive(Debug)]
pub struct LiveAudioBridge {
    pub graph: SpatialAudioGraph,
    sfx_bank: Vec<Vec<f32>>,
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
            sfx_bank: synthesize_builtin_sfx_bank(sr),
            emitter_slots: BTreeMap::new(),
            stereo_scratch: vec![0.0; 4800 * 2],
            sample_rate: sr,
            samples_pushed_total: 0,
        }
    }

    #[must_use]
    pub const fn total_samples_pushed(&self) -> u64 {
        self.samples_pushed_total
    }

    /// Synchronizes ECS 3D emitters & `ScriptSfxEvent`s, renders one frame's stereo audio block,
    /// and pushes samples into `ring` without heap allocations on steady-state frames (`AUD-005`).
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
                let clip_id = match bus {
                    AudioBus::Music | AudioBus::Ambient => 2,
                    AudioBus::Voice => 1,
                    AudioBus::Master | AudioBus::Sfx => 0,
                };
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

        // 2. Drain one-shot `ScriptSfxEvent`s emitted by Luau / C# scripts (`SCR-002`, `AUD-002`).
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

        // 3. Mix stereo render block and push lock-free into WASAPI `SpscSampleRing`.
        let frames = ((self.sample_rate * dt_sec.clamp(0.002, 0.050)).round() as usize)
            .clamp(64, self.stereo_scratch.len() / 2);
        let sample_len = frames * 2;
        let clip_refs: [&[f32]; 4] = [
            &self.sfx_bank[0],
            &self.sfx_bank[1],
            &self.sfx_bank[2],
            &self.sfx_bank[3],
        ];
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
    fn live_audio_bridge_spatializes_ecs_emitters_jolt_occlusion_and_script_sfx_into_ring() {
        let mut world = World::new();
        #[cfg(feature = "physics")]
        {
            let mut jolt = monorok_jolt::JoltWorld::new();
            // Stone wall at Z = -3 blocking direct line of sight from camera (0, 1.5, 5) to emitter (0, 1.5, -6).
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
                bus_id: 4, // Ambient
                gain_db: -3.0,
                occluded: false,
                attenuation: 0.05,
            },
        );

        #[cfg(feature = "scripting")]
        world.events.send(monorok_script::ScriptSfxEvent {
            bus_id: 2,
            gain_db: -1.0,
        });

        let ring = SpscSampleRing::with_power_of_two_capacity(4096);
        let mut bridge = LiveAudioBridge::default();
        let pushed = bridge.step_and_push_to_ring(
            &mut world,
            Vec3::new(0.0, 1.5, 5.0),
            Vec3::ZERO,
            1.0 / 60.0,
            &ring,
        );
        assert_eq!(pushed, 1600); // 800 stereo frames at 48 kHz / 60 Hz
        assert!(bridge.graph.active_voice_count() >= 1);
        // Approaching at +35 m/s along +Z toward camera at +5Z shifts pitch > 1.0!
        assert!(bridge.graph.voice_effective_pitch(0).unwrap() > 1.08);

        let mut popped = vec![0.0_f32; 1600];
        assert_eq!(ring.pop_samples_or_silence(&mut popped), 1600);
        assert!(popped.iter().any(|&s| s.abs() > 0.005));
    }
}
