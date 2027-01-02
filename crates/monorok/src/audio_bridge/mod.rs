//! Live ECS-to-WASAPI real-time 3D audio bridge (`AUD-002`..`AUD-010`).
//!
//! Synchronizes `World::audio_emitters` (3D `Transform`, `Velocity` Doppler, custom [`AudioClipBinding`],
//! Top-K multi-path `AcousticPortalGraph` diffraction + `stereo_spread`, and 3D Pinna HRTF),
//! casts 6 local listener geometry rays into `PhysicsWorld` for dynamic early reflections & Sabine `RT60`,
//! automatically synthesizes 3D modal collision audio from `PhysicsWorld::collision_events()`,
//! manages crossfaded looping `Music`/`Ambient` streams, and pushes lock-free stereo blocks into
//! [`monorok_platform::SpscSampleRing`].

mod mixer;
mod planner;
#[cfg(test)]
mod tests;

pub use mixer::LiveAudioBridge;
pub use planner::AudioScenePlanner;

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

use monorok_audio::{
    AcousticMaterial, AcousticPortalGraph, AudioBus, AudioListener3d, ReverbZone3D,
    SpatialVoiceDesc,
};
use monorok_core::Vec3;
use monorok_ecs::Entity;

use mixer::{bus_index, db_to_linear};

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
