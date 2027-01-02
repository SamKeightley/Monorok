//! Live ECS-to-WASAPI real-time 3D audio bridge (`AUD-002`..`AUD-010`).
//!
//! Synchronizes `World::audio_emitters` (3D `Transform`, `Velocity` Doppler, custom [`AudioClipBinding`],
//! Top-K multi-path `AcousticPortalGraph` diffraction + `stereo_spread`, and 3D Pinna HRTF),
//! casts 6 local listener geometry rays into `PhysicsWorld` for dynamic early reflections & Sabine `RT60`,
//! automatically synthesizes 3D modal collision audio from `PhysicsWorld::collision_events()`,
//! manages crossfaded looping `Music`/`Ambient` streams, and pushes lock-free stereo blocks into
//! [`monorok_platform::SpscSampleRing`].

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

use monorok_audio::{
    evaluate_listener_room_acoustics, evaluate_reverb_zones, synthesize_builtin_sfx_bank,
    synthesize_footstep_pcm, synthesize_modal_impact_pcm, AcousticMaterial, AcousticPortalGraph,
    AcousticPropagationResult, AcousticPropagationScratch, AudioBus, AudioListener3d,
    DynamicRoomAcoustics, ListenerRoomProbe, LookaheadTruePeakLimiter, OnePoleSmoother,
    ReverbZone3D, SidechainCompressor, SpatialAudioGraph, SpatialVoiceDesc,
};
use monorok_core::Vec3;
use monorok_ecs::{Entity, World};
use monorok_platform::SpscSampleRing;

/// Total number of built-in procedural + modal + footstep clips pre-registered in [`LiveAudioBridge`].
pub const BUILTIN_AUDIO_CLIP_COUNT: u16 = 13;

/// Strongly typed handle into [`LiveAudioBridge`]'s runtime PCM clip bank (`AUD-002`, `AUD-004`, `AUD-010`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct AudioClipId(pub u16);

impl AudioClipId {
    pub const STONE_IMPACT: Self = Self(0);
    pub const CHIME_PING: Self = Self(1);
    pub const WARM_PAD_LOOP: Self = Self(2);
    pub const ALERT_PULSE: Self = Self(3);
    pub const MODAL_STONE: Self = Self(4);
    pub const MODAL_METAL: Self = Self(5);
    pub const MODAL_GLASS: Self = Self(6);
    pub const MODAL_WOOD: Self = Self(7);
    pub const MODAL_WATER: Self = Self(8);
    pub const MODAL_SNOW: Self = Self(9);
    pub const FOOTSTEP_STONE: Self = Self(10);
    pub const FOOTSTEP_METAL: Self = Self(11);
    pub const FOOTSTEP_SNOW: Self = Self(12);

    #[must_use]
    pub const fn for_modal_material(mat: AcousticMaterial) -> Self {
        match mat {
            AcousticMaterial::Stone | AcousticMaterial::Velvet => Self::MODAL_STONE,
            AcousticMaterial::Metal => Self::MODAL_METAL,
            AcousticMaterial::Glass => Self::MODAL_GLASS,
            AcousticMaterial::Wood => Self::MODAL_WOOD,
            AcousticMaterial::Water => Self::MODAL_WATER,
            AcousticMaterial::Snow => Self::MODAL_SNOW,
        }
    }
}

/// Optional custom ECS component binding a specific [`AudioClipId`] to an entity's `AudioEmitter`.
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

/// Shared host audio command queue embedded in [`crate::EngineContext`] (`Game` loop) and inserted
/// as a `World` resource in [`crate::AppBuilder`] (`Plugin` systems), providing identical 2D/3D SFX,
/// WAV/OGG asset loading, crossfaded Music/Ambient loops, bus gains, `ReverbZone3D`s, and
/// `AcousticPortal` control across both API styles (`AUD-002`..`AUD-010`).
#[derive(Clone, Debug)]
pub struct AudioHostQueue {
    pending_clips: Vec<(bool, Vec<f32>)>,
    pending_replacements: Vec<(AudioClipId, bool, Vec<f32>)>,
    next_clip_id: u16,
    pending_one_shots: Vec<OneShotAudioCmd>,
    pending_loop_cmds: Vec<LoopStreamCmd>,
    pending_bus_gains: Vec<(AudioBus, f32)>,
    pending_reverb_zones: Vec<ReverbZone3D>,
    pending_clear_reverb_zones: bool,
    pending_portals: Option<Vec<monorok_audio::AcousticPortal>>,
    pending_portal_toggles: Vec<(u16, bool)>,
}

impl Default for AudioHostQueue {
    fn default() -> Self {
        Self::new()
    }
}

impl AudioHostQueue {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            pending_clips: Vec::new(),
            pending_replacements: Vec::new(),
            next_clip_id: BUILTIN_AUDIO_CLIP_COUNT,
            pending_one_shots: Vec::new(),
            pending_loop_cmds: Vec::new(),
            pending_bus_gains: Vec::new(),
            pending_reverb_zones: Vec::new(),
            pending_clear_reverb_zones: false,
            pending_portals: None,
            pending_portal_toggles: Vec::new(),
        }
    }

    /// Registers a mono 48 kHz PCM clip for playback via [`Self::play_sfx_2d`] / [`Self::play_sfx_3d`].
    pub fn register_pcm_48k(&mut self, mono_pcm: Vec<f32>) -> AudioClipId {
        let id = AudioClipId(self.next_clip_id);
        self.next_clip_id = self.next_clip_id.saturating_add(1);
        self.pending_clips.push((false, mono_pcm));
        id
    }

    /// Registers an interleaved stereo (L, R) 48 kHz PCM clip for 2D `Music` / `Ambient` loops
    /// without collapsing to mono.
    pub fn register_stereo_pcm_48k(&mut self, stereo_lr_pcm: Vec<f32>) -> AudioClipId {
        let id = AudioClipId(self.next_clip_id);
        self.next_clip_id = self.next_clip_id.saturating_add(1);
        self.pending_clips.push((true, stereo_lr_pcm));
        id
    }

    /// Replaces the mono 48 kHz PCM buffer of an existing [`AudioClipId`] slot in place.
    pub fn replace_pcm_48k(&mut self, id: AudioClipId, mono_pcm: Vec<f32>) {
        self.pending_replacements.push((id, false, mono_pcm));
    }

    /// Replaces the interleaved stereo 48 kHz PCM buffer of an existing [`AudioClipId`] slot in place.
    pub fn replace_stereo_pcm_48k(&mut self, id: AudioClipId, stereo_lr_pcm: Vec<f32>) {
        self.pending_replacements.push((id, true, stereo_lr_pcm));
    }

    /// Decodes any `8/16/24/32-bit PCM` or `IEEE float` `.wav` file, resamples to 48 kHz mono,
    /// and queues it for registration in [`LiveAudioBridge`] (`AST-001`, `AUD-004`).
    ///
    /// # Errors
    /// Returns [`monorok_assets::AssetError`] if `.wav` parsing fails.
    #[cfg(feature = "codecs")]
    pub fn load_wav_bytes(
        &mut self,
        wav_bytes: &[u8],
    ) -> Result<AudioClipId, monorok_assets::AssetError> {
        let wav = monorok_codecs::decode_wav_any(wav_bytes)?;
        Ok(self.register_pcm_48k(monorok_codecs::downmix_and_resample_mono(&wav, 48_000)))
    }

    /// Decodes an `OggS` audio stream, resamples to 48 kHz mono, and queues it (`AUD-004`).
    ///
    /// # Errors
    /// Returns [`monorok_assets::AssetError`] if `.ogg` decoding or CRC-32 validation fails.
    #[cfg(feature = "codecs")]
    pub fn load_ogg_bytes(
        &mut self,
        ogg_bytes: &[u8],
    ) -> Result<AudioClipId, monorok_assets::AssetError> {
        let wav = monorok_codecs::decode_ogg_audio(ogg_bytes)?;
        Ok(self.register_pcm_48k(monorok_codecs::downmix_and_resample_mono(&wav, 48_000)))
    }

    pub fn play_sfx_2d(&mut self, clip: AudioClipId, gain_db: f32) {
        self.play_sfx_2d_on_bus(clip, AudioBus::Sfx, gain_db);
    }

    pub fn play_sfx_2d_on_bus(&mut self, clip: AudioClipId, bus: AudioBus, gain_db: f32) {
        self.pending_one_shots.push(OneShotAudioCmd {
            clip,
            bus,
            gain_db,
            pitch: 1.0,
            spatial_3d: None,
        });
    }

    pub fn play_voice_2d(&mut self, clip: AudioClipId, gain_db: f32) {
        self.play_sfx_2d_on_bus(clip, AudioBus::Voice, gain_db);
    }

    pub fn play_sfx_3d(&mut self, clip: AudioClipId, position: Vec3, velocity: Vec3, gain_db: f32) {
        self.play_sfx_3d_pitched(clip, position, velocity, gain_db, 1.0);
    }

    pub fn play_sfx_3d_on_bus(
        &mut self,
        clip: AudioClipId,
        bus: AudioBus,
        position: Vec3,
        velocity: Vec3,
        gain_db: f32,
        pitch: f32,
    ) {
        self.pending_one_shots.push(OneShotAudioCmd {
            clip,
            bus,
            gain_db,
            pitch,
            spatial_3d: Some((position, velocity)),
        });
    }

    pub fn play_voice_3d(
        &mut self,
        clip: AudioClipId,
        position: Vec3,
        velocity: Vec3,
        gain_db: f32,
    ) {
        self.play_sfx_3d_on_bus(clip, AudioBus::Voice, position, velocity, gain_db, 1.0);
    }

    pub fn play_sfx_3d_pitched(
        &mut self,
        clip: AudioClipId,
        position: Vec3,
        velocity: Vec3,
        gain_db: f32,
        pitch: f32,
    ) {
        self.pending_one_shots.push(OneShotAudioCmd {
            clip,
            bus: AudioBus::Sfx,
            gain_db,
            pitch,
            spatial_3d: Some((position, velocity)),
        });
    }

    pub fn play_music_loop(&mut self, clip: AudioClipId, gain_db: f32, crossfade_sec: f32) {
        self.pending_loop_cmds.push(LoopStreamCmd::Play {
            bus: AudioBus::Music,
            clip,
            target_gain_db: gain_db,
            crossfade_sec,
        });
    }

    pub fn stop_music(&mut self, fade_out_sec: f32) {
        self.pending_loop_cmds.push(LoopStreamCmd::Stop {
            bus: AudioBus::Music,
            fade_out_sec,
        });
    }

    pub fn play_ambient_loop(&mut self, clip: AudioClipId, gain_db: f32, crossfade_sec: f32) {
        self.pending_loop_cmds.push(LoopStreamCmd::Play {
            bus: AudioBus::Ambient,
            clip,
            target_gain_db: gain_db,
            crossfade_sec,
        });
    }

    pub fn stop_ambient(&mut self, fade_out_sec: f32) {
        self.pending_loop_cmds.push(LoopStreamCmd::Stop {
            bus: AudioBus::Ambient,
            fade_out_sec,
        });
    }

    pub fn set_bus_gain_db(&mut self, bus: AudioBus, gain_db: f32) {
        self.pending_bus_gains.push((bus, gain_db));
    }

    pub fn add_reverb_zone(&mut self, zone: ReverbZone3D) {
        self.pending_reverb_zones.push(zone);
    }

    pub fn clear_reverb_zones(&mut self) {
        self.pending_reverb_zones.clear();
        self.pending_clear_reverb_zones = true;
    }

    pub fn set_acoustic_portals(&mut self, portals: Vec<monorok_audio::AcousticPortal>) {
        self.pending_portal_toggles.clear();
        self.pending_portals = Some(portals);
    }

    pub fn set_acoustic_portal_open(&mut self, portal_id: u16, open: bool) {
        self.pending_portal_toggles.push((portal_id, open));
    }

    /// Drains all queued clips, bus gains, reverb zones, portals, loops, and one-shot commands into `live_audio`.
    pub fn flush_into(&mut self, live_audio: &mut LiveAudioBridge) {
        for (is_stereo, pcm) in self.pending_clips.drain(..) {
            if is_stereo {
                let _ = live_audio.register_stereo_clip(pcm);
            } else {
                let _ = live_audio.register_mono_clip(pcm);
            }
        }
        for (id, is_stereo, pcm) in self.pending_replacements.drain(..) {
            if is_stereo {
                let _ = live_audio.replace_stereo_clip(id, pcm);
            } else {
                let _ = live_audio.replace_mono_clip(id, pcm);
            }
        }
        for (bus, db) in self.pending_bus_gains.drain(..) {
            live_audio.graph.set_bus_gain_db(bus, db);
            live_audio.bus_gain_linear[bus_index(bus)] = db_to_linear(db);
        }
        if self.pending_clear_reverb_zones {
            live_audio.reverb_zones.clear();
            self.pending_clear_reverb_zones = false;
        }
        for zone in self.pending_reverb_zones.drain(..) {
            live_audio.reverb_zones.push(zone);
        }
        if let Some(portals) = self.pending_portals.take() {
            live_audio.portal_graph = AcousticPortalGraph::from_portals(portals);
        }
        for (pid, open) in self.pending_portal_toggles.drain(..) {
            let _ = live_audio.portal_graph.set_portal_open(pid, open);
        }
        for lcmd in self.pending_loop_cmds.drain(..) {
            live_audio.queue_loop_cmd(lcmd);
        }
        for cmd in self.pending_one_shots.drain(..) {
            live_audio.queue_one_shot(cmd);
        }
    }

    /// Drains all queued clips, bus gains, reverb zones, portals, loops, and one-shot commands
    /// into the main-thread [`AudioScenePlanner`] and lock-free [`AudioCmdRing`] without ever
    /// contending with the audio mixer thread (`AUD-005`).
    pub fn flush_into_planner_and_ring(
        &mut self,
        planner: &mut AudioScenePlanner,
        cmd_ring: &AudioCmdRing<AudioMixerCommand>,
    ) {
        for (is_stereo, pcm) in self.pending_clips.drain(..) {
            let _ = cmd_ring.try_push(AudioMixerCommand::RegisterClip { is_stereo, pcm });
        }
        for (id, is_stereo, pcm) in self.pending_replacements.drain(..) {
            let _ = cmd_ring.try_push(AudioMixerCommand::ReplaceClip { id, is_stereo, pcm });
        }
        for (bus, gain_db) in self.pending_bus_gains.drain(..) {
            let _ = cmd_ring.try_push(AudioMixerCommand::SetBusGainDb { bus, gain_db });
        }
        if self.pending_clear_reverb_zones {
            planner.reverb_zones.clear();
            self.pending_clear_reverb_zones = false;
        }
        for zone in self.pending_reverb_zones.drain(..) {
            planner.reverb_zones.push(zone);
        }
        if let Some(portals) = self.pending_portals.take() {
            planner.portal_graph = AcousticPortalGraph::from_portals(portals);
        }
        for (pid, open) in self.pending_portal_toggles.drain(..) {
            let _ = planner.portal_graph.set_portal_open(pid, open);
        }
        for lcmd in self.pending_loop_cmds.drain(..) {
            let _ = cmd_ring.try_push(AudioMixerCommand::LoopCmd(lcmd));
        }
        for cmd in self.pending_one_shots.drain(..) {
            planner.pending_one_shots.push(cmd);
        }
    }
}

#[repr(align(64))]
#[derive(Debug)]
struct CacheLineAtomicUsize(AtomicUsize);

/// Compact acoustic parameter / voice command sent from the main thread to the dedicated audio
/// mixer thread across [`AudioCmdRing`] (`AUD-005`). All physics and portal raycasts are already
/// resolved off the mixer thread before commands are enqueued.
#[derive(Clone, Debug)]
pub enum AudioMixerCommand {
    RegisterClip {
        is_stereo: bool,
        pcm: Vec<f32>,
    },
    ReplaceClip {
        id: AudioClipId,
        is_stereo: bool,
        pcm: Vec<f32>,
    },
    SetBusGainDb {
        bus: AudioBus,
        gain_db: f32,
    },
    LoopCmd(LoopStreamCmd),
    SetListener(AudioListener3d),
    SetRoomAcoustics {
        tap_left_sec: f32,
        tap_right_sec: f32,
        slapback_mix: f32,
        slapback_feedback: f32,
        reverb_wet: f32,
        reverb_feedback: f32,
    },
    SyncEmitter {
        entity: Entity,
        clip_id: u16,
        bus: AudioBus,
        gain_db: f32,
        falloff_scale: f32,
        apparent_pos: Vec3,
        velocity: Vec3,
        obstruction: f32,
        cutoff_hz: f32,
        dry_gain: f32,
        reverb_send: f32,
        stereo_spread: f32,
    },
    StopEmitter {
        entity: Entity,
    },
    SpawnOneShot {
        desc: SpatialVoiceDesc,
        cutoff_override_hz: Option<f32>,
        transmission_gain: f32,
    },
    /// Marks the end of a main-thread frame batch so the mixer flushes coalesced spatial params once.
    CommitFrame,
}

/// Bounded power-of-2 wait-free SPSC command ring (`#![forbid(unsafe_code)]`) with cache-line
/// separated `#[repr(align(64))]` atomic `head` and `tail` cursors (`AUD-005`).
///
/// Because producer and consumer own strictly disjoint slot ranges (`[tail .. head + cap)` vs
/// `[head .. tail)`), per-slot interior mutability never contends.
#[derive(Debug)]
pub struct AudioCmdRing<T = AudioMixerCommand> {
    head: CacheLineAtomicUsize,
    tail: CacheLineAtomicUsize,
    capacity: usize,
    mask: usize,
    slots: Box<[Mutex<Option<T>>]>,
}

impl<T> AudioCmdRing<T> {
    /// Creates a bounded SPSC ring whose capacity is rounded up to a power of two (`>= 16`).
    #[must_use]
    pub fn with_power_of_two_capacity(min_capacity: usize) -> Self {
        let capacity = min_capacity.max(16).next_power_of_two();
        let slots: Vec<Mutex<Option<T>>> = (0..capacity).map(|_| Mutex::new(None)).collect();
        Self {
            head: CacheLineAtomicUsize(AtomicUsize::new(0)),
            tail: CacheLineAtomicUsize(AtomicUsize::new(0)),
            capacity,
            mask: capacity - 1,
            slots: slots.into_boxed_slice(),
        }
    }

    #[must_use]
    pub const fn capacity(&self) -> usize {
        self.capacity
    }

    #[must_use]
    pub fn len(&self) -> usize {
        let tail = self.tail.0.load(Ordering::Acquire);
        let head = self.head.0.load(Ordering::Acquire);
        tail.wrapping_sub(head)
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Enqueues `value` without blocking.
    ///
    /// # Errors
    /// Returns `Err(value)` if the bounded ring is full.
    pub fn try_push(&self, value: T) -> Result<(), T> {
        let tail = self.tail.0.load(Ordering::Relaxed);
        let head = self.head.0.load(Ordering::Acquire);
        if tail.wrapping_sub(head) >= self.capacity {
            return Err(value);
        }
        let idx = tail & self.mask;
        match self.slots[idx].lock() {
            Ok(mut guard) => *guard = Some(value),
            Err(poisoned) => *poisoned.into_inner() = Some(value),
        }
        self.tail.0.store(tail.wrapping_add(1), Ordering::Release);
        Ok(())
    }

    /// Dequeues the oldest command without blocking, returning `None` if empty.
    pub fn try_pop(&self) -> Option<T> {
        let head = self.head.0.load(Ordering::Relaxed);
        let tail = self.tail.0.load(Ordering::Acquire);
        if head == tail {
            return None;
        }
        let idx = head & self.mask;
        let item = match self.slots[idx].lock() {
            Ok(mut guard) => guard.take(),
            Err(poisoned) => poisoned.into_inner().take(),
        };
        self.head.0.store(head.wrapping_add(1), Ordering::Release);
        item
    }
}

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
    pending_one_shots: Vec<OneShotAudioCmd>,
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

#[derive(Clone, Copy, Debug)]
struct FadingLoopVoice {
    slot: usize,
    bus: AudioBus,
    current_db: f32,
    target_db: f32,
    rate_db_per_sec: f32,
    stop_at_target: bool,
}

#[derive(Clone, Copy, Debug)]
struct FadingStereoLoopVoice {
    clip: AudioClipId,
    bus: AudioBus,
    frame_cursor: usize,
    current_db: f32,
    target_db: f32,
    rate_db_per_sec: f32,
    stop_at_target: bool,
    gain_smoother: OnePoleSmoother,
}

const fn bus_index(bus: AudioBus) -> usize {
    match bus {
        AudioBus::Master => 0,
        AudioBus::Music => 1,
        AudioBus::Sfx => 2,
        AudioBus::Voice => 3,
        AudioBus::Ambient => 4,
    }
}

fn db_to_linear(db: f32) -> f32 {
    if db <= -80.0 {
        0.0
    } else {
        10.0_f32.powf(db * 0.05)
    }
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

#[cfg(feature = "physics")]
const fn acoustic_from_surface(surface: monorok_physics::PhysicsSurfaceKind) -> AcousticMaterial {
    match surface {
        monorok_physics::PhysicsSurfaceKind::Stone => AcousticMaterial::Stone,
        monorok_physics::PhysicsSurfaceKind::Metal => AcousticMaterial::Metal,
        monorok_physics::PhysicsSurfaceKind::Glass => AcousticMaterial::Glass,
        monorok_physics::PhysicsSurfaceKind::Wood => AcousticMaterial::Wood,
        monorok_physics::PhysicsSurfaceKind::Water => AcousticMaterial::Water,
        monorok_physics::PhysicsSurfaceKind::Snow => AcousticMaterial::Snow,
    }
}

/// Bridges `monorok_ecs::World` emitters, custom `.wav`/`.ogg` clips, crossfaded `Music`/`Ambient`
/// loops, `ReverbZone3D`s, 6-ray listener room probes, Top-K `AcousticPortalGraph` tunnel
/// diffraction, coupled `PhysicsWorld` modal impact synthesis, and script SFX events into WASAPI.
#[derive(Debug)]
pub struct LiveAudioBridge {
    pub graph: SpatialAudioGraph,
    pub reverb_zones: Vec<ReverbZone3D>,
    pub portal_graph: AcousticPortalGraph,
    pub outdoor_reverb: (f32, f32),
    pub auto_physics_impact_audio: bool,
    pub maintain_ring_cushion: bool,
    pub last_room_probe: ListenerRoomProbe,
    pub last_room_acoustics: DynamicRoomAcoustics,
    prev_listener_pos: Option<Vec3>,
    last_physics_event_frame: Option<u64>,
    sfx_bank: Vec<Vec<f32>>,
    stereo_clips: BTreeMap<AudioClipId, Vec<f32>>,
    bus_gain_linear: [f32; 5],
    one_shot_queue: Vec<OneShotAudioCmd>,
    loop_cmd_queue: Vec<LoopStreamCmd>,
    active_loops: Vec<FadingLoopVoice>,
    active_stereo_loops: Vec<FadingStereoLoopVoice>,
    stereo_music_ducker: SidechainCompressor,
    stereo_output_limiter: LookaheadTruePeakLimiter,
    stereo_duck_scratch: Vec<f32>,
    emitter_slots: BTreeMap<Entity, usize>,
    emitter_acoustics_cache: BTreeMap<Entity, (Vec3, f32, f32, f32, f32, f32)>,
    portal_probe_cursor: usize,
    room_probe_tick: u32,
    last_room_probe_pos: Option<Vec3>,
    stale_entities_scratch: Vec<Entity>,
    propagation_scratch: AcousticPropagationScratch,
    propagation_out: AcousticPropagationResult,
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
        let mut sfx_bank = synthesize_builtin_sfx_bank(sr);
        sfx_bank.push(synthesize_modal_impact_pcm(
            sr,
            AcousticMaterial::Stone,
            0.9,
        ));
        sfx_bank.push(synthesize_modal_impact_pcm(
            sr,
            AcousticMaterial::Metal,
            1.1,
        ));
        sfx_bank.push(synthesize_modal_impact_pcm(
            sr,
            AcousticMaterial::Glass,
            1.25,
        ));
        sfx_bank.push(synthesize_modal_impact_pcm(
            sr,
            AcousticMaterial::Wood,
            0.85,
        ));
        sfx_bank.push(synthesize_modal_impact_pcm(
            sr,
            AcousticMaterial::Water,
            0.6,
        ));
        sfx_bank.push(synthesize_modal_impact_pcm(sr, AcousticMaterial::Snow, 0.5));
        sfx_bank.push(synthesize_footstep_pcm(sr, AcousticMaterial::Stone));
        sfx_bank.push(synthesize_footstep_pcm(sr, AcousticMaterial::Metal));
        sfx_bank.push(synthesize_footstep_pcm(sr, AcousticMaterial::Snow));
        debug_assert_eq!(sfx_bank.len(), usize::from(BUILTIN_AUDIO_CLIP_COUNT));

        let default_probe = ListenerRoomProbe::default();
        let default_room = evaluate_listener_room_acoustics(&default_probe);
        Self {
            graph: SpatialAudioGraph::new(sr),
            reverb_zones: Vec::new(),
            portal_graph: AcousticPortalGraph::new(),
            outdoor_reverb: (0.18, 0.65),
            auto_physics_impact_audio: true,
            maintain_ring_cushion: false,
            last_room_probe: default_probe,
            last_room_acoustics: default_room,
            prev_listener_pos: None,
            last_physics_event_frame: None,
            sfx_bank,
            stereo_clips: BTreeMap::new(),
            bus_gain_linear: [1.0; 5],
            one_shot_queue: Vec::new(),
            loop_cmd_queue: Vec::new(),
            active_loops: Vec::new(),
            active_stereo_loops: Vec::new(),
            stereo_music_ducker: SidechainCompressor::new(sr, -20.0, 6.0, 4.0, 120.0),
            stereo_output_limiter: LookaheadTruePeakLimiter::new(sr, -0.3, 80.0),
            stereo_duck_scratch: vec![1.0; 9600],
            emitter_slots: BTreeMap::new(),
            emitter_acoustics_cache: BTreeMap::new(),
            portal_probe_cursor: 0,
            room_probe_tick: 0,
            last_room_probe_pos: None,
            stale_entities_scratch: Vec::new(),
            propagation_scratch: AcousticPropagationScratch::new(),
            propagation_out: AcousticPropagationResult::default(),
            stereo_scratch: vec![0.0; 9600 * 2],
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
        self.active_loops.len() + self.active_stereo_loops.len()
    }

    /// Registers a mono 48 kHz PCM buffer into the runtime clip bank and returns its [`AudioClipId`].
    pub fn register_mono_clip(&mut self, mono_pcm: Vec<f32>) -> AudioClipId {
        let id = self.sfx_bank.len().min(usize::from(u16::MAX)) as u16;
        self.sfx_bank.push(mono_pcm);
        AudioClipId(id)
    }

    /// Registers an interleaved stereo (L, R) 48 kHz PCM clip for 2D `Music` / `Ambient` loops.
    pub fn register_stereo_clip(&mut self, stereo_lr_pcm: Vec<f32>) -> AudioClipId {
        let id = self.register_mono_clip(Vec::new());
        self.stereo_clips.insert(id, stereo_lr_pcm);
        id
    }

    /// Replaces the PCM buffer of an existing [`AudioClipId`] slot in place (for streaming/swapping
    /// music tracks or FMV audio without growing the clip bank).
    pub fn replace_mono_clip(&mut self, id: AudioClipId, mono_pcm: Vec<f32>) -> bool {
        let Some(slot) = self.sfx_bank.get_mut(usize::from(id.0)) else {
            return false;
        };
        *slot = mono_pcm;
        let _ = self.stereo_clips.remove(&id);
        true
    }

    /// Replaces the interleaved stereo (L, R) PCM buffer of an existing [`AudioClipId`] slot.
    pub fn replace_stereo_clip(&mut self, id: AudioClipId, stereo_lr_pcm: Vec<f32>) -> bool {
        let Some(slot) = self.sfx_bank.get_mut(usize::from(id.0)) else {
            return false;
        };
        slot.clear();
        self.stereo_clips.insert(id, stereo_lr_pcm);
        for sv in &mut self.active_stereo_loops {
            if sv.clip == id {
                sv.frame_cursor = 0;
            }
        }
        true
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

    /// Applies one compact [`AudioMixerCommand`] from the lock-free [`AudioCmdRing`] without
    /// performing any physics or portal raycasts on the mixer thread (`AUD-005`).
    #[allow(clippy::too_many_lines)]
    pub fn apply_command(&mut self, cmd: AudioMixerCommand) {
        match cmd {
            AudioMixerCommand::RegisterClip { is_stereo, pcm } => {
                if is_stereo {
                    let _ = self.register_stereo_clip(pcm);
                } else {
                    let _ = self.register_mono_clip(pcm);
                }
            }
            AudioMixerCommand::ReplaceClip { id, is_stereo, pcm } => {
                if is_stereo {
                    let _ = self.replace_stereo_clip(id, pcm);
                } else {
                    let _ = self.replace_mono_clip(id, pcm);
                }
            }
            AudioMixerCommand::SetBusGainDb { bus, gain_db } => {
                self.graph.set_bus_gain_db(bus, gain_db);
                self.bus_gain_linear[bus_index(bus)] = db_to_linear(gain_db);
            }
            AudioMixerCommand::LoopCmd(lcmd) => {
                self.queue_loop_cmd(lcmd);
            }
            AudioMixerCommand::SetListener(listener) => {
                self.graph.set_listener_deferred(listener);
            }
            AudioMixerCommand::SetRoomAcoustics {
                tap_left_sec,
                tap_right_sec,
                slapback_mix,
                slapback_feedback,
                reverb_wet,
                reverb_feedback,
            } => {
                self.graph.slapback.set_dynamic_taps(
                    self.sample_rate,
                    tap_left_sec,
                    tap_right_sec,
                    slapback_mix,
                    slapback_feedback,
                );
                self.graph
                    .reverb
                    .set_room_params(reverb_wet, reverb_feedback);
            }
            AudioMixerCommand::SyncEmitter {
                entity,
                clip_id,
                bus,
                gain_db,
                falloff_scale,
                apparent_pos,
                velocity,
                obstruction,
                cutoff_hz,
                dry_gain,
                reverb_send,
                stereo_spread,
            } => {
                let active_slot = self
                    .emitter_slots
                    .get(&entity)
                    .copied()
                    .filter(|&slot| self.graph.is_voice_active(slot));
                if let Some(slot) = active_slot {
                    self.graph.update_emitter_voice_deferred(
                        slot,
                        gain_db,
                        falloff_scale,
                        apparent_pos,
                        velocity,
                        obstruction,
                        cutoff_hz,
                        dry_gain,
                        reverb_send,
                        stereo_spread,
                    );
                } else {
                    self.emitter_slots.remove(&entity);
                    if let Some(slot) = self.graph.spawn_voice_with_propagation(
                        SpatialVoiceDesc {
                            clip_id,
                            bus,
                            gain_db,
                            base_pitch: 1.0,
                            position: apparent_pos,
                            velocity,
                            falloff_scale,
                            doppler_scale: 1.0,
                            obstruction,
                            reverb_send,
                            stereo_spread,
                            spawn_delay_ms: 0.0,
                            spatialized: true,
                            looping: true,
                            priority: 16,
                        },
                        Some(cutoff_hz),
                        dry_gain,
                        true,
                    ) {
                        self.emitter_slots.insert(entity, slot);
                    }
                }
            }
            AudioMixerCommand::StopEmitter { entity } => {
                if let Some(slot) = self.emitter_slots.remove(&entity) {
                    self.graph.stop_voice(slot);
                }
            }
            AudioMixerCommand::SpawnOneShot {
                desc,
                cutoff_override_hz,
                transmission_gain,
            } => {
                let _ = self.graph.spawn_voice_with_propagation(
                    desc,
                    cutoff_override_hz,
                    transmission_gain,
                    true,
                );
            }
            AudioMixerCommand::CommitFrame => {
                self.process_loop_fades(0.0);
                self.graph.flush_dirty_spatial_params();
            }
        }
    }

    /// Drains all pending commands from the lock-free [`AudioCmdRing`] into the mixer graph
    /// and flushes coalesced spatial voice parameters (`<= 1×/voice/drain`).
    pub fn drain_command_ring(&mut self, ring: &AudioCmdRing<AudioMixerCommand>) -> usize {
        let mut count = 0usize;
        while let Some(cmd) = ring.try_pop() {
            self.apply_command(cmd);
            count += 1;
        }
        if count > 0 {
            self.process_loop_fades(0.0);
            self.graph.flush_dirty_spatial_params();
        }
        count
    }

    #[allow(clippy::too_many_lines)]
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
                    for sv in &mut self.active_stereo_loops {
                        if sv.bus == bus && !sv.stop_at_target {
                            if fade <= 1e-3 {
                                sv.current_db = -60.0;
                                sv.target_db = -60.0;
                                sv.stop_at_target = true;
                            } else {
                                sv.target_db = -60.0;
                                sv.rate_db_per_sec = ((sv.current_db + 60.0).abs() / fade).max(6.0);
                                sv.stop_at_target = true;
                            }
                        }
                    }

                    let start_db = if fade <= 1e-3 { target_gain_db } else { -48.0 };
                    let rate = if fade <= 1e-3 {
                        1_000.0
                    } else {
                        ((target_gain_db - start_db).abs() / fade).max(6.0)
                    };
                    if self.stereo_clips.contains_key(&clip) {
                        let init_gain = db_to_linear(start_db)
                            * self.bus_gain_linear[bus_index(bus)]
                            * self.bus_gain_linear[0];
                        self.active_stereo_loops.push(FadingStereoLoopVoice {
                            clip,
                            bus,
                            frame_cursor: 0,
                            current_db: start_db,
                            target_db: target_gain_db,
                            rate_db_per_sec: rate,
                            stop_at_target: false,
                            gain_smoother: OnePoleSmoother::new(init_gain, self.sample_rate, 6.0),
                        });
                    } else {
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
                    for sv in &mut self.active_stereo_loops {
                        if sv.bus == bus {
                            if fade <= 1e-3 {
                                sv.current_db = -60.0;
                                sv.target_db = -60.0;
                                sv.stop_at_target = true;
                            } else {
                                sv.target_db = -60.0;
                                sv.rate_db_per_sec = ((sv.current_db + 60.0).abs() / fade).max(6.0);
                                sv.stop_at_target = true;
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
        let mut sidx = 0usize;
        while sidx < self.active_stereo_loops.len() {
            let sv = &mut self.active_stereo_loops[sidx];
            let diff = sv.target_db - sv.current_db;
            let max_step = sv.rate_db_per_sec * step_dt;
            let remove = if diff.abs() <= max_step {
                sv.current_db = sv.target_db;
                sv.stop_at_target
            } else {
                sv.current_db += diff.signum() * max_step;
                false
            };
            if remove {
                self.active_stereo_loops.swap_remove(sidx);
            } else {
                sidx += 1;
            }
        }
    }

    fn mix_stereo_loops_into(&mut self, frames: usize) {
        if self.active_stereo_loops.is_empty() || frames == 0 {
            return;
        }
        let master = self.bus_gain_linear[0];
        let out = &mut self.stereo_scratch[..frames * 2];
        if self.stereo_duck_scratch.len() < frames {
            self.stereo_duck_scratch.resize(frames, 1.0);
        }
        let duck_buf = &mut self.stereo_duck_scratch[..frames];
        self.stereo_music_ducker.enabled = self.graph.music_ducker.enabled;
        for (f, duck_slot) in duck_buf.iter_mut().enumerate() {
            let key_peak = out[f * 2].abs().max(out[f * 2 + 1].abs());
            *duck_slot = self.stereo_music_ducker.next_duck_gain(key_peak);
        }

        for sv in &mut self.active_stereo_loops {
            let Some(pcm) = self.stereo_clips.get(&sv.clip) else {
                continue;
            };
            let total_frames = pcm.len() / 2;
            if total_frames == 0 {
                continue;
            }
            let target_gain =
                db_to_linear(sv.current_db) * self.bus_gain_linear[bus_index(sv.bus)] * master;
            sv.gain_smoother.set_target(target_gain);
            let apply_duck = sv.bus == AudioBus::Music;
            let mut cur = sv.frame_cursor % total_frames;
            for (f, &duck) in duck_buf.iter().enumerate() {
                let g = sv.gain_smoother.next_value() * if apply_duck { duck } else { 1.0 };
                out[f * 2] += pcm[cur * 2] * g;
                out[f * 2 + 1] += pcm[cur * 2 + 1] * g;
                cur += 1;
                if cur == total_frames {
                    cur = 0;
                }
            }
            sv.frame_cursor = cur;
        }

        self.stereo_output_limiter.limit_block_in_place(out);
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
        let dyn_room = evaluate_listener_room_acoustics(&probe);
        self.last_room_probe = probe;
        self.last_room_acoustics = dyn_room;

        self.graph.slapback.set_dynamic_taps(
            self.sample_rate,
            dyn_room.tap_left_sec,
            dyn_room.tap_right_sec,
            dyn_room.slapback_mix,
            dyn_room.slapback_feedback,
        );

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
                    self.one_shot_queue.push(OneShotAudioCmd {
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

    /// Synchronizes ECS 3D emitters, listener pose, 6-ray geometry reverb, `ReverbZone3D`s,
    /// coupled `PhysicsWorld` modal impacts, queued loop commands, one-shot SFX, and
    /// `ScriptSfxEvent`s into `self.graph` without mixing audio samples (`< 50 µs` on main thread
    /// when a dedicated background feeder thread drives [`Self::mix_cushion_to_ring`]).
    #[allow(clippy::too_many_lines)]
    pub fn sync_world_state(
        &mut self,
        world: &mut World,
        camera_eye: Vec3,
        camera_target: Vec3,
        dt_sec: f32,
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
            // Ignore sudden camera teleports / level spawns (> 2 m jump in a single frame)
            // and cap listener Doppler speed to 12 m/s so frame-time spikes never warble pitch.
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

        self.graph.set_listener_deferred(AudioListener3d {
            position: camera_eye,
            right,
            forward: fwd,
            up,
            velocity: listener_vel,
        });
        // Refresh listener->portal visibility cache once per frame instead of per emitter.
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

        if self.reverb_zones.is_empty() {
            if has_physics_probe && self.last_room_acoustics.enclosure_factor > 0.20 {
                self.graph.reverb.set_room_params(
                    self.last_room_acoustics.reverb_wet,
                    self.last_room_acoustics.reverb_feedback,
                );
            } else {
                self.graph
                    .reverb
                    .set_room_params(self.outdoor_reverb.0, self.outdoor_reverb.1);
                if !has_physics_probe {
                    self.graph.slapback.mix = 0.12;
                }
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
            self.graph.reverb.set_room_params(wet, fb);
            if has_physics_probe {
                self.graph.slapback.mix = self
                    .last_room_acoustics
                    .slapback_mix
                    .max((wet * 0.45).clamp(0.08, 0.48));
            } else {
                self.graph.slapback.mix = (wet * 0.56).clamp(0.08, 0.52);
            }
        }

        // Spawn/stop any queued `Music` and `Ambient` looping channels immediately; continuous
        // dB crossfade stepping happens per mixed block (`dt = 0.0` here when background-fed).
        self.process_loop_fades(0.0);

        // Retire voices whose ECS `AudioEmitter` entity was despawned without allocating.
        self.stale_entities_scratch.clear();
        for (&ent, &slot) in &self.emitter_slots {
            if world.audio_emitters.get(ent).is_none() {
                self.graph.stop_voice(slot);
                self.stale_entities_scratch.push(ent);
            }
        }
        for ent in self.stale_entities_scratch.drain(..) {
            self.emitter_slots.remove(&ent);
            self.emitter_acoustics_cache.remove(&ent);
        }

        // 1. Sync persistent ECS `AudioEmitter` components (amortized round-robin Top-K portal
        //    diffraction raycasts + distance skip > 64 m, stereo spread, Doppler, & Pinna HRTF).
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
                        // Far emitter (> 64 m): skip portal raycasts completely!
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

            let active_slot = self
                .emitter_slots
                .get(&entity)
                .copied()
                .filter(|&slot| self.graph.is_voice_active(slot));
            if let Some(slot) = active_slot {
                self.graph.update_emitter_voice_deferred(
                    slot,
                    emitter.gain_db,
                    emitter.attenuation.max(0.02),
                    apparent_pos,
                    vel,
                    obstruction,
                    cutoff_hz,
                    dry_gain,
                    rev_send,
                    spread,
                );
            } else {
                self.emitter_slots.remove(&entity);
                let bus = bus_from_id(emitter.bus_id);
                let default_clip = match bus {
                    AudioBus::Music | AudioBus::Ambient => 2,
                    AudioBus::Voice => 1,
                    AudioBus::Master | AudioBus::Sfx => 0,
                };
                let clip_id = world
                    .get_custom::<AudioClipBinding>(entity)
                    .map_or(default_clip, |b| b.0 .0);
                if let Some(slot) = self.graph.spawn_voice_with_propagation(
                    SpatialVoiceDesc {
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
                        stereo_spread: spread,
                        spawn_delay_ms: 0.0,
                        spatialized: true,
                        looping: true,
                        priority: 16,
                    },
                    Some(cutoff_hz),
                    dry_gain,
                    true,
                ) {
                    self.emitter_slots.insert(entity, slot);
                }
            }
        }

        // 2. Drain gameplay & physics modal one-shot 2D / 3D commands (portal-diffracted + speed-of-sound delayed!).
        for cmd in self.one_shot_queue.drain(..) {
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

                    let _ = self.graph.spawn_voice_with_propagation(
                        SpatialVoiceDesc {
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
                        Some(fc),
                        dg,
                        true,
                    );
                }
                None => {
                    let _ = self.graph.spawn_voice_with_propagation(
                        SpatialVoiceDesc {
                            clip_id: cmd.clip.0,
                            bus: cmd.bus,
                            gain_db: cmd.gain_db,
                            base_pitch: cmd.pitch.clamp(0.25, 4.0),
                            spatialized: false,
                            looping: false,
                            priority: 22,
                            ..SpatialVoiceDesc::default()
                        },
                        None,
                        1.0,
                        true,
                    );
                }
            }
        }

        // 3. Drain one-shot `ScriptSfxEvent`s emitted by Luau / C# scripts (`SCR-002`, `AUD-002`).
        #[cfg(feature = "scripting")]
        if let Some(sfx_events) = world.events.channel_mut::<monorok_script::ScriptSfxEvent>() {
            for &ev in sfx_events.iter() {
                let bus = bus_from_id(ev.bus_id);
                let clip_id = u16::from(bus == AudioBus::Voice);
                let _ = self.graph.spawn_voice_with_propagation(
                    SpatialVoiceDesc {
                        clip_id,
                        bus,
                        gain_db: ev.gain_db,
                        spatialized: false,
                        looping: false,
                        priority: 24,
                        ..SpatialVoiceDesc::default()
                    },
                    None,
                    1.0,
                    true,
                );
            }
            sfx_events.clear();
        }

        // Coalesce all spatial parameter refreshes to strictly 1× per active voice per frame!
        self.graph.flush_dirty_spatial_params();
    }

    /// Background feeder entry point: tops up `ring` to `target_cushion_frames` in steady `512`-frame
    /// (`10.67 ms`) stereo blocks so WASAPI playback stays 100% glitch-free even across multi-second
    /// main-thread level loads or GPU pipeline builds.
    pub fn mix_cushion_to_ring(
        &mut self,
        ring: &SpscSampleRing,
        target_cushion_frames: usize,
    ) -> usize {
        const BLOCK_FRAMES: usize = 512;
        const SAMPLE_LEN: usize = BLOCK_FRAMES * 2;
        let block_dt = (BLOCK_FRAMES as f32) / self.sample_rate.max(8_000.0);
        let mut total_pushed = 0usize;
        for _ in 0..16 {
            let avail_frames = ring.available() / 2;
            if avail_frames >= target_cushion_frames {
                break;
            }
            self.process_loop_fades(block_dt);
            self.graph
                .render_stereo_block(&self.sfx_bank, &mut self.stereo_scratch[..SAMPLE_LEN]);
            self.mix_stereo_loops_into(BLOCK_FRAMES);
            let pushed = ring.push_samples(&self.stereo_scratch[..SAMPLE_LEN]);
            self.samples_pushed_total += pushed as u64;
            total_pushed += pushed;
            if pushed < SAMPLE_LEN {
                break;
            }
        }
        total_pushed
    }

    /// Mixes one frame's stereo block (after commands have already been drained via
    /// [`Self::drain_command_ring`]) and pushes it into `ring` (`AUD-005`).
    pub fn mix_frame_to_ring(&mut self, dt_sec: f32, ring: &SpscSampleRing) -> usize {
        self.process_loop_fades(dt_sec);

        // Mix stereo render block over all registered clips without allocating `Vec<&[f32]>`.
        let max_frames = self.stereo_scratch.len() / 2;
        let (frames, post_underrun_reseed) = if self.maintain_ring_cushion {
            const TARGET_CUSHION_FRAMES: usize = 3_840; // 80 ms @ 48 kHz
            const HIGH_WATER_FRAMES: usize = 6_720; // 140 ms @ 48 kHz
            let avail_frames = ring.available() / 2;
            let base = ((self.sample_rate * dt_sec.clamp(0.002, 0.100)).round() as usize)
                .clamp(64, max_frames);
            if avail_frames == 0 {
                // Ring completely drained (e.g. after a multi-second level load): re-establish the
                // 70 ms safety cushion before mixing and apply a short click-free fade-in ramp.
                self.stereo_scratch[..6_720].fill(0.0);
                let _ = ring.push_samples(&self.stereo_scratch[..6_720]);
                (base, true)
            } else if avail_frames < TARGET_CUSHION_FRAMES {
                let nudge = ((TARGET_CUSHION_FRAMES - avail_frames) / 16).clamp(1, 64);
                ((base + nudge).min(max_frames), false)
            } else if avail_frames > HIGH_WATER_FRAMES {
                let trim = ((avail_frames - HIGH_WATER_FRAMES) / 16).clamp(1, 48);
                (base.saturating_sub(trim).max(64), false)
            } else {
                (base, false)
            }
        } else {
            (
                ((self.sample_rate * dt_sec.clamp(0.002, 0.050)).round() as usize)
                    .clamp(64, max_frames),
                false,
            )
        };
        let sample_len = frames * 2;
        self.graph
            .render_stereo_block(&self.sfx_bank, &mut self.stereo_scratch[..sample_len]);
        self.mix_stereo_loops_into(frames);
        if post_underrun_reseed {
            let ramp_frames = frames.min(128);
            for f in 0..ramp_frames {
                let g = (f as f32) / (ramp_frames as f32);
                self.stereo_scratch[f * 2] *= g;
                self.stereo_scratch[f * 2 + 1] *= g;
            }
        }
        let pushed = ring.push_samples(&self.stereo_scratch[..sample_len]);
        self.samples_pushed_total += pushed as u64;
        pushed
    }

    /// Synchronizes ECS 3D emitters, crossfaded `Music`/`Ambient` loops, 6-ray geometry reverb,
    /// `ReverbZone3D`s, coupled `PhysicsWorld` modal impacts, one-shot SFX, and `ScriptSfxEvent`s,
    /// mixes one frame's stereo block, and pushes into `ring` (`AUD-005`, `AUD-010`).
    pub fn step_and_push_to_ring(
        &mut self,
        world: &mut World,
        camera_eye: Vec3,
        camera_target: Vec3,
        dt_sec: f32,
        ring: &SpscSampleRing,
    ) -> usize {
        self.sync_world_state(world, camera_eye, camera_target, dt_sec);
        self.mix_frame_to_ring(dt_sec, ring)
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
        let cmd_ring =
            Arc::new(AudioCmdRing::<AudioMixerCommand>::with_power_of_two_capacity(1024));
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
}
