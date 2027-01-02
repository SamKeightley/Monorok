use std::collections::{BTreeMap, BTreeSet};

use monorok_audio::{
    evaluate_listener_room_acoustics, evaluate_reverb_zones, AcousticPortalGraph,
    AcousticPropagationResult, AcousticPropagationScratch, AudioBus, AudioListener3d,
    DynamicRoomAcoustics, ListenerRoomProbe, ReverbZone3D, SpatialVoiceDesc,
};
use monorok_core::Vec3;
use monorok_ecs::{Entity, World};

#[cfg(feature = "physics")]
use super::mixer::acoustic_from_surface;
use super::mixer::bus_from_id;
use super::{AudioClipBinding, AudioClipId, AudioCmdRing, AudioMixerCommand, OneShotAudioCmd};

/// Main-thread acoustic scene planner executing 6-ray room geometry probes, `ReverbZone3D`
/// evaluation, coupled physics collision modal impacts, and Top-K `AcousticPortalGraph`
/// diffraction completely off the audio mixer thread, publishing compact [`AudioMixerCommand`]s
/// into [`AudioCmdRing`] (`AUD-005`, `AUD-009`, `AUD-010`).
#[derive(Debug)]
pub struct AudioScenePlanner {
    pub reverb_zones: Vec<ReverbZone3D>,
    pub portal_graph: AcousticPortalGraph,
    pub outdoor_reverb: (f32, f32),
    pub auto_physics_impact_audio: bool,
    pub last_room_probe: ListenerRoomProbe,
    pub last_room_acoustics: DynamicRoomAcoustics,
    prev_listener_pos: Option<Vec3>,
    last_physics_event_frame: Option<u64>,
    pub(super) pending_one_shots: Vec<OneShotAudioCmd>,
    tracked_emitters: BTreeSet<Entity>,
    emitter_acoustics_cache: BTreeMap<Entity, (Vec3, f32, f32, f32, f32, f32)>,
    portal_probe_cursor: usize,
    room_probe_tick: u32,
    last_room_probe_pos: Option<Vec3>,
    stale_entities_scratch: Vec<Entity>,
    propagation_scratch: AcousticPropagationScratch,
    propagation_out: AcousticPropagationResult,
}

impl Default for AudioScenePlanner {
    fn default() -> Self {
        Self::new()
    }
}

impl AudioScenePlanner {
    #[must_use]
    pub fn new() -> Self {
        let default_probe = ListenerRoomProbe::default();
        let default_room = evaluate_listener_room_acoustics(&default_probe);
        Self {
            reverb_zones: Vec::new(),
            portal_graph: AcousticPortalGraph::new(),
            outdoor_reverb: (0.18, 0.65),
            auto_physics_impact_audio: true,
            last_room_probe: default_probe,
            last_room_acoustics: default_room,
            prev_listener_pos: None,
            last_physics_event_frame: None,
            pending_one_shots: Vec::new(),
            tracked_emitters: BTreeSet::new(),
            emitter_acoustics_cache: BTreeMap::new(),
            portal_probe_cursor: 0,
            room_probe_tick: 0,
            last_room_probe_pos: None,
            stale_entities_scratch: Vec::new(),
            propagation_scratch: AcousticPropagationScratch::new(),
            propagation_out: AcousticPropagationResult::default(),
        }
    }

    #[cfg(feature = "physics")]
    fn probe_room_and_coupled_impacts(
        &mut self,
        physics: &monorok_physics::PhysicsWorld,
        camera_eye: Vec3,
        right: Vec3,
        fwd: Vec3,
        up: Vec3,
    ) {
        let dirs = [right, -right, up, -up, fwd, -fwd];
        let mut probe = ListenerRoomProbe::default();
        for (i, &dir) in dirs.iter().enumerate() {
            if let Some(hit) = physics.cast_ray(camera_eye, dir, 28.0) {
                probe.wall_distances_m[i] = hit.distance;
                if let Some(b) = physics.body(hit.body) {
                    probe.wall_materials[i] = acoustic_from_surface(b.classify_surface());
                }
            }
        }
        self.last_room_probe = probe;
        self.last_room_acoustics = evaluate_listener_room_acoustics(&probe);

        if self.auto_physics_impact_audio && self.last_physics_event_frame != Some(physics.frame) {
            self.last_physics_event_frame = Some(physics.frame);
            for ev in physics.collision_events() {
                if let monorok_physics::CollisionEvent::Started(ha, hb) = *ev {
                    let (Some(ba), Some(bb)) = (physics.body(ha), physics.body(hb)) else {
                        continue;
                    };
                    let rel_speed = (ba.velocity - bb.velocity).length();
                    if rel_speed < 0.70 {
                        continue;
                    }
                    let dyn_body = if ba.inv_mass >= bb.inv_mass { ba } else { bb };
                    let mut combined = *dyn_body;
                    combined.restitution = ba.restitution.max(bb.restitution);
                    combined.friction = ba.friction.min(bb.friction);
                    let mat = acoustic_from_surface(combined.classify_surface());
                    let contact_pos = if ba.inv_mass > 0.0 && bb.inv_mass == 0.0 {
                        ba.position
                    } else if bb.inv_mass > 0.0 && ba.inv_mass == 0.0 {
                        bb.position
                    } else {
                        (ba.position + bb.position) * 0.5
                    };
                    let speed_norm = ((rel_speed - 0.70) / 8.5).clamp(0.0, 1.0);
                    let gain_db = -17.0 + speed_norm * 15.5;
                    let radius = dyn_body.shape.bounding_radius().clamp(0.15, 1.5);
                    let pitch = (0.62 / radius.sqrt()).clamp(0.72, 1.45);
                    self.pending_one_shots.push(OneShotAudioCmd {
                        clip: AudioClipId::for_modal_material(mat),
                        bus: AudioBus::Sfx,
                        gain_db,
                        pitch,
                        spatial_3d: Some((contact_pos, dyn_body.velocity * 0.25)),
                    });
                }
            }
        }
    }

    /// Evaluates listener kinematics, room acoustics, portal diffraction, ECS emitters, one-shots,
    /// and script SFX on the main/worker thread and pushes compact updates into `cmd_ring`.
    #[allow(clippy::too_many_lines)]
    pub fn plan_world_frame(
        &mut self,
        world: &mut World,
        camera_eye: Vec3,
        camera_target: Vec3,
        dt_sec: f32,
        cmd_ring: &AudioCmdRing<AudioMixerCommand>,
    ) {
        let fwd = {
            let f = (camera_target - camera_eye).normalize_or_zero();
            if f == Vec3::ZERO {
                Vec3::NEG_Z
            } else {
                f
            }
        };
        let right = {
            let r = fwd.cross(Vec3::Y).normalize_or_zero();
            if r == Vec3::ZERO {
                Vec3::X
            } else {
                r
            }
        };
        let up = right.cross(fwd).normalize_or_zero();
        let listener_vel = self.prev_listener_pos.map_or(Vec3::ZERO, |prev| {
            let delta = camera_eye - prev;
            if delta.length_sq() > 4.0 {
                Vec3::ZERO
            } else {
                let raw_v = delta / dt_sec.max(1e-3);
                let spd = raw_v.length();
                if spd > 12.0 {
                    raw_v * (12.0 / spd)
                } else {
                    raw_v
                }
            }
        });
        self.prev_listener_pos = Some(camera_eye);

        let _ = cmd_ring.try_push(AudioMixerCommand::SetListener(AudioListener3d {
            position: camera_eye,
            right,
            forward: fwd,
            up,
            velocity: listener_vel,
        }));

        // Refresh listener->portal visibility cache once per frame (never per emitter!).
        self.portal_graph.invalidate_listener_visibility();

        #[cfg(feature = "physics")]
        let has_physics_probe =
            if let Some(physics) = world.resource::<monorok_physics::PhysicsWorld>() {
                let moved_far = self
                    .last_room_probe_pos
                    .is_none_or(|prev_p| (camera_eye - prev_p).length_sq() > 0.0625);
                if moved_far || self.room_probe_tick.trailing_zeros() >= 2 {
                    self.probe_room_and_coupled_impacts(physics, camera_eye, right, fwd, up);
                    self.last_room_probe_pos = Some(camera_eye);
                } else if self.auto_physics_impact_audio
                    && self.last_physics_event_frame != Some(physics.frame)
                {
                    self.probe_room_and_coupled_impacts(physics, camera_eye, right, fwd, up);
                }
                self.room_probe_tick = self.room_probe_tick.wrapping_add(1);
                true
            } else {
                false
            };
        #[cfg(not(feature = "physics"))]
        let has_physics_probe = false;

        let (reverb_wet, reverb_feedback, slapback_mix, slapback_feedback) =
            if self.reverb_zones.is_empty() {
                if has_physics_probe && self.last_room_acoustics.enclosure_factor > 0.20 {
                    (
                        self.last_room_acoustics.reverb_wet,
                        self.last_room_acoustics.reverb_feedback,
                        self.last_room_acoustics.slapback_mix,
                        self.last_room_acoustics.slapback_feedback,
                    )
                } else {
                    (
                        self.outdoor_reverb.0,
                        self.outdoor_reverb.1,
                        if has_physics_probe {
                            self.last_room_acoustics.slapback_mix
                        } else {
                            0.12
                        },
                        self.last_room_acoustics.slapback_feedback,
                    )
                }
            } else {
                let base_wet = if has_physics_probe {
                    self.last_room_acoustics.reverb_wet
                } else {
                    self.outdoor_reverb.0
                };
                let base_fb = if has_physics_probe {
                    self.last_room_acoustics.reverb_feedback
                } else {
                    self.outdoor_reverb.1
                };
                let (wet, fb) =
                    evaluate_reverb_zones(&self.reverb_zones, camera_eye, base_wet, base_fb);
                let slap_m = if has_physics_probe {
                    self.last_room_acoustics
                        .slapback_mix
                        .max((wet * 0.45).clamp(0.08, 0.48))
                } else {
                    (wet * 0.56).clamp(0.08, 0.52)
                };
                (wet, fb, slap_m, self.last_room_acoustics.slapback_feedback)
            };

        let _ = cmd_ring.try_push(AudioMixerCommand::SetRoomAcoustics {
            tap_left_sec: self.last_room_acoustics.tap_left_sec,
            tap_right_sec: self.last_room_acoustics.tap_right_sec,
            slapback_mix,
            slapback_feedback,
            reverb_wet,
            reverb_feedback,
        });

        // Retire voices whose ECS `AudioEmitter` entity was despawned without allocating.
        self.stale_entities_scratch.clear();
        for &ent in &self.tracked_emitters {
            if world.audio_emitters.get(ent).is_none() {
                self.stale_entities_scratch.push(ent);
            }
        }
        for ent in self.stale_entities_scratch.drain(..) {
            self.tracked_emitters.remove(&ent);
            self.emitter_acoustics_cache.remove(&ent);
            let _ = cmd_ring.try_push(AudioMixerCommand::StopEmitter { entity: ent });
        }

        let emitter_total = world.audio_emitters.len();
        let probe_budget = emitter_total.clamp(1, 8);
        let probe_start = if emitter_total > 0 {
            self.portal_probe_cursor % emitter_total
        } else {
            0
        };
        self.portal_probe_cursor = self.portal_probe_cursor.wrapping_add(probe_budget);

        for (em_idx, (entity, emitter)) in world.audio_emitters.iter().enumerate() {
            let pos = world
                .transforms
                .get(entity)
                .map_or(Vec3::ZERO, |tr| tr.position);
            let vel = world
                .velocities
                .get(entity)
                .map_or(Vec3::ZERO, |v| v.linear);

            #[cfg(feature = "physics")]
            let (apparent_pos, obstruction, cutoff_hz, dry_gain, rev_send, spread) =
                if let Some(physics) = world.resource::<monorok_physics::PhysicsWorld>() {
                    let dist_sq = (pos - camera_eye).length_sq();
                    let in_probe_window = if emitter_total <= probe_budget {
                        true
                    } else {
                        let rel = (em_idx + emitter_total - probe_start) % emitter_total;
                        rel < probe_budget
                    };
                    let cached_entry = self.emitter_acoustics_cache.get(&entity).copied();
                    if dist_sq > 4_096.0 {
                        let obs = if emitter.occluded { 0.85 } else { 0.15 };
                        (pos, obs, 9_000.0, 0.85, 0.35, 0.0)
                    } else if !in_probe_window && cached_entry.is_some() {
                        let (c_pos, c_obs, c_fc, c_dry, c_rev, c_sp) =
                            cached_entry.unwrap_or((pos, 0.0, 18_000.0, 1.0, 0.25, 0.0));
                        let eff_pos = if c_obs < 0.05 { pos } else { c_pos };
                        (eff_pos, c_obs, c_fc, c_dry, c_rev, c_sp)
                    } else {
                        self.portal_graph.solve_propagation_into(
                            camera_eye,
                            right,
                            pos,
                            &mut self.propagation_scratch,
                            &mut self.propagation_out,
                            |o, d| {
                                let delta = d - o;
                                let dist = delta.length();
                                dist > 0.06
                                    && physics.cast_ray(o, delta / dist, dist - 0.03).is_some()
                            },
                        );
                        let prop = &self.propagation_out;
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
                        let solved = (
                            prop.apparent_position,
                            obs,
                            fc,
                            prop.dry_transmission_gain,
                            prop.reverb_send,
                            prop.stereo_spread,
                        );
                        self.emitter_acoustics_cache.insert(entity, solved);
                        solved
                    }
                } else {
                    let obs = if emitter.occluded { 0.85 } else { 0.0 };
                    let fc = 18_000.0 * (450.0_f32 / 18_000.0).powf(obs);
                    (pos, obs, fc, 1.0 - obs * 0.55, 0.30, 0.0)
                };
            #[cfg(not(feature = "physics"))]
            let (apparent_pos, obstruction, cutoff_hz, dry_gain, rev_send, spread) = {
                let obs = if emitter.occluded { 0.85 } else { 0.0 };
                let fc = 18_000.0 * (450.0_f32 / 18_000.0).powf(obs);
                (pos, obs, fc, 1.0 - obs * 0.55, 0.30, 0.0)
            };

            self.tracked_emitters.insert(entity);
            let bus = bus_from_id(emitter.bus_id);
            let default_clip = match bus {
                AudioBus::Music | AudioBus::Ambient => 2,
                AudioBus::Voice => 1,
                AudioBus::Master | AudioBus::Sfx => 0,
            };
            let clip_id = world
                .get_custom::<AudioClipBinding>(entity)
                .map_or(default_clip, |b| b.0 .0);
            let _ = cmd_ring.try_push(AudioMixerCommand::SyncEmitter {
                entity,
                clip_id,
                bus,
                gain_db: emitter.gain_db,
                falloff_scale: emitter.attenuation.max(0.02),
                apparent_pos,
                velocity: vel,
                obstruction,
                cutoff_hz,
                dry_gain,
                reverb_send: rev_send,
                stereo_spread: spread,
            });
        }

        // Drain gameplay & physics modal one-shot 2D / 3D commands.
        for cmd in self.pending_one_shots.drain(..) {
            match cmd.spatial_3d {
                Some((p, v)) => {
                    #[cfg(feature = "physics")]
                    let (app_pos, obs, fc, dg, rsend, spread, delay_ms) =
                        if let Some(physics) = world.resource::<monorok_physics::PhysicsWorld>() {
                            self.portal_graph.solve_propagation_into(
                                camera_eye,
                                right,
                                p,
                                &mut self.propagation_scratch,
                                &mut self.propagation_out,
                                |o, d| {
                                    let delta = d - o;
                                    let dist = delta.length();
                                    dist > 0.06
                                        && physics.cast_ray(o, delta / dist, dist - 0.03).is_some()
                                },
                            );
                            let prop = &self.propagation_out;
                            (
                                prop.apparent_position,
                                prop.direct_obstruction,
                                prop.lowpass_cutoff_hz,
                                prop.dry_transmission_gain,
                                prop.reverb_send,
                                prop.stereo_spread,
                                prop.arrival_delay_ms,
                            )
                        } else {
                            let d = (p - camera_eye).length();
                            (
                                p,
                                0.0,
                                18_000.0,
                                1.0,
                                0.38,
                                0.0,
                                (d / monorok_audio::SPEED_OF_SOUND_MPS) * 1_000.0,
                            )
                        };
                    #[cfg(not(feature = "physics"))]
                    let (app_pos, obs, fc, dg, rsend, spread, delay_ms) = {
                        let d = (p - camera_eye).length();
                        (
                            p,
                            0.0,
                            18_000.0,
                            1.0,
                            0.38,
                            0.0,
                            (d / monorok_audio::SPEED_OF_SOUND_MPS) * 1_000.0,
                        )
                    };
                    let _ = cmd_ring.try_push(AudioMixerCommand::SpawnOneShot {
                        desc: SpatialVoiceDesc {
                            clip_id: cmd.clip.0,
                            bus: cmd.bus,
                            gain_db: cmd.gain_db,
                            base_pitch: cmd.pitch.clamp(0.25, 4.0),
                            position: app_pos,
                            velocity: v,
                            obstruction: obs,
                            reverb_send: rsend,
                            stereo_spread: spread,
                            spawn_delay_ms: delay_ms,
                            spatialized: true,
                            looping: false,
                            priority: 22,
                            ..SpatialVoiceDesc::default()
                        },
                        cutoff_override_hz: Some(fc),
                        transmission_gain: dg,
                    });
                }
                None => {
                    let _ = cmd_ring.try_push(AudioMixerCommand::SpawnOneShot {
                        desc: SpatialVoiceDesc {
                            clip_id: cmd.clip.0,
                            bus: cmd.bus,
                            gain_db: cmd.gain_db,
                            base_pitch: cmd.pitch.clamp(0.25, 4.0),
                            spatialized: false,
                            looping: false,
                            priority: 22,
                            ..SpatialVoiceDesc::default()
                        },
                        cutoff_override_hz: None,
                        transmission_gain: 1.0,
                    });
                }
            }
        }

        // Drain one-shot `ScriptSfxEvent`s emitted by Luau / C# scripts.
        #[cfg(feature = "scripting")]
        if let Some(sfx_events) = world.events.channel_mut::<monorok_script::ScriptSfxEvent>() {
            for &ev in sfx_events.iter() {
                let bus = bus_from_id(ev.bus_id);
                let clip_id = u16::from(bus == AudioBus::Voice);
                let _ = cmd_ring.try_push(AudioMixerCommand::SpawnOneShot {
                    desc: SpatialVoiceDesc {
                        clip_id,
                        bus,
                        gain_db: ev.gain_db,
                        spatialized: false,
                        looping: false,
                        priority: 24,
                        ..SpatialVoiceDesc::default()
                    },
                    cutoff_override_hz: None,
                    transmission_gain: 1.0,
                });
            }
            sfx_events.clear();
        }

        let _ = cmd_ring.try_push(AudioMixerCommand::CommitFrame);
    }
}
