//! Fixed-capacity 32-voice polyphonic pool with fractional pitch resampling, deterministic
//! lowest-audibility voice stealing, and allocation-free command queue (`AUD-002`, `AUD-005`, `AUD-007`).

use crate::{db_to_linear, AudioBus};

pub const MAX_HARDWARE_VOICES: usize = 32;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlayVoiceDesc {
    pub clip_id: u16,
    pub bus: AudioBus,
    pub gain_db: f32,
    pub pitch_ratio: f32,
    pub pan: f32, // -1.0 left .. +1.0 right
    pub priority: u8,
    pub looping: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum AudioCommand {
    Play(PlayVoiceDesc),
    StopClip { clip_id: u16 },
    SetBusGainDb { bus: AudioBus, gain_db: f32 },
}

/// Pre-allocated command buffer drained at the start of each audio render block (`AUD-005`).
#[derive(Clone, Debug)]
pub struct AudioCommandQueue {
    commands: Vec<AudioCommand>,
    capacity: usize,
}

impl Default for AudioCommandQueue {
    fn default() -> Self {
        Self::with_capacity(128)
    }
}

impl AudioCommandQueue {
    #[must_use]
    pub fn with_capacity(capacity: usize) -> Self {
        let cap = capacity.max(8);
        Self {
            commands: Vec::with_capacity(cap),
            capacity: cap,
        }
    }

    pub fn push(&mut self, cmd: AudioCommand) -> bool {
        if self.commands.len() >= self.capacity {
            return false;
        }
        self.commands.push(cmd);
        true
    }

    pub fn drain(&mut self) -> std::vec::Drain<'_, AudioCommand> {
        self.commands.drain(..)
    }
}

#[derive(Clone, Copy, Debug)]
struct ActiveVoice {
    active: bool,
    desc: PlayVoiceDesc,
    linear_gain: f32,
    cursor_frames: f64,
}

impl Default for ActiveVoice {
    fn default() -> Self {
        Self {
            active: false,
            desc: PlayVoiceDesc {
                clip_id: 0,
                bus: AudioBus::Sfx,
                gain_db: 0.0,
                pitch_ratio: 1.0,
                pan: 0.0,
                priority: 0,
                looping: false,
            },
            linear_gain: 0.0,
            cursor_frames: 0.0,
        }
    }
}

/// Zero-allocation 32-voice polyphonic submixer with deterministic priority stealing (`AUD-002`, `AUD-007`).
#[derive(Clone, Debug)]
pub struct VoicePool {
    voices: [ActiveVoice; MAX_HARDWARE_VOICES],
    bus_gains: [f32; 5],
    stolen_voices: u64,
}

impl Default for VoicePool {
    fn default() -> Self {
        Self::new()
    }
}

impl VoicePool {
    #[must_use]
    pub fn new() -> Self {
        Self {
            voices: [ActiveVoice::default(); MAX_HARDWARE_VOICES],
            bus_gains: [1.0; 5],
            stolen_voices: 0,
        }
    }

    #[must_use]
    pub fn active_voice_count(&self) -> usize {
        self.voices.iter().filter(|v| v.active).count()
    }

    #[must_use]
    pub const fn stolen_voice_count(&self) -> u64 {
        self.stolen_voices
    }

    pub fn apply_commands(&mut self, queue: &mut AudioCommandQueue) {
        for cmd in queue.drain() {
            match cmd {
                AudioCommand::Play(desc) => {
                    let _ = self.trigger_voice(desc);
                }
                AudioCommand::StopClip { clip_id } => {
                    for v in &mut self.voices {
                        if v.active && v.desc.clip_id == clip_id {
                            v.active = false;
                        }
                    }
                }
                AudioCommand::SetBusGainDb { bus, gain_db } => {
                    self.bus_gains[bus as usize] = db_to_linear(gain_db);
                }
            }
        }
    }

    /// Allocates a free voice or steals the lowest-priority / quietest voice (`AUD-007`).
    pub fn trigger_voice(&mut self, desc: PlayVoiceDesc) -> Option<usize> {
        let linear_gain = db_to_linear(desc.gain_db);
        if let Some(free_slot) = self.voices.iter().position(|v| !v.active) {
            self.voices[free_slot] = ActiveVoice {
                active: true,
                desc,
                linear_gain,
                cursor_frames: 0.0,
            };
            return Some(free_slot);
        }

        // Steal the active voice with lowest `(priority, linear_gain)` if incoming priority >= victim's.
        let (victim_idx, victim) = self.voices.iter().enumerate().min_by(|(_, a), (_, b)| {
            a.desc
                .priority
                .cmp(&b.desc.priority)
                .then_with(|| a.linear_gain.total_cmp(&b.linear_gain))
        })?;

        if desc.priority >= victim.desc.priority {
            self.voices[victim_idx] = ActiveVoice {
                active: true,
                desc,
                linear_gain,
                cursor_frames: 0.0,
            };
            self.stolen_voices += 1;
            Some(victim_idx)
        } else {
            None
        }
    }

    /// Mixes all active voices using fractional linear pitch resampling into `stereo_out` without heap allocations.
    pub fn mix_clip_bank(&mut self, clips: &[&[f32]], stereo_out: &mut [f32]) {
        stereo_out.fill(0.0);
        let frames = stereo_out.len() / 2;
        let master = self.bus_gains[AudioBus::Master as usize];

        for voice in &mut self.voices {
            if !voice.active {
                continue;
            }
            let Some(&pcm) = clips.get(voice.desc.clip_id as usize) else {
                voice.active = false;
                continue;
            };
            if pcm.is_empty() {
                voice.active = false;
                continue;
            }

            let step = f64::from(voice.desc.pitch_ratio.clamp(0.125, 4.0));
            let bus_gain = self.bus_gains[voice.desc.bus as usize] * master * voice.linear_gain;
            let pan_norm = f32::midpoint(voice.desc.pan.clamp(-1.0, 1.0), 1.0);
            let gain_l = bus_gain * (1.0 - pan_norm).sqrt();
            let gain_r = bus_gain * pan_norm.sqrt();

            for frame_idx in 0..frames {
                let mut idx0 = voice.cursor_frames as usize;
                if idx0 >= pcm.len() {
                    if voice.desc.looping {
                        voice.cursor_frames %= pcm.len() as f64;
                        idx0 = voice.cursor_frames as usize;
                    } else {
                        voice.active = false;
                        break;
                    }
                }
                let idx1 = if idx0 + 1 < pcm.len() {
                    idx0 + 1
                } else if voice.desc.looping {
                    0
                } else {
                    idx0
                };
                let frac = (voice.cursor_frames - (idx0 as f64)) as f32;
                let sample = pcm[idx0] + (pcm[idx1] - pcm[idx0]) * frac;

                stereo_out[frame_idx * 2] += sample * gain_l;
                stereo_out[frame_idx * 2 + 1] += sample * gain_r;
                voice.cursor_frames += step;
            }
        }

        for s in stereo_out.iter_mut() {
            *s = s.clamp(-0.99, 0.99);
        }
    }
}

/// Fixed ring-buffer sample capacity (`8,192` `f32` samples = `32 KiB < 64 KiB` budget) for
/// zero-full-decode long-form music/dialogue streaming (`AUD-006`).
pub const STREAMING_RING_SAMPLES: usize = 8_192;

/// Bounded `< 64 KiB` ring-window streaming audio track supporting mono or interleaved stereo
/// chunk feeding, seamless loop wrap, and 4-point Hermite fractional resampling (`AUD-006`).
#[derive(Clone, Debug)]
pub struct StreamingAudioTrack {
    ring: Box<[f32]>,
    channels: u8,
    pub bus: AudioBus,
    pub gain_db: f32,
    pub pitch_ratio: f32,
    pub looping: bool,
    write_frames: u64,
    read_cursor_frames: f64,
    eof_reached: bool,
}

impl StreamingAudioTrack {
    #[must_use]
    pub fn new(channels: u8, bus: AudioBus, gain_db: f32, looping: bool) -> Self {
        Self {
            ring: vec![0.0; STREAMING_RING_SAMPLES].into_boxed_slice(),
            channels: channels.clamp(1, 2),
            bus,
            gain_db,
            pitch_ratio: 1.0,
            looping,
            write_frames: 0,
            read_cursor_frames: 0.0,
            eof_reached: false,
        }
    }

    /// Exact heap footprint of the internal sample ring (`32,768` bytes `< 64 KiB`).
    #[must_use]
    pub const fn ring_footprint_bytes(&self) -> usize {
        STREAMING_RING_SAMPLES * std::mem::size_of::<f32>()
    }

    #[must_use]
    pub const fn ring_frame_capacity(&self) -> usize {
        STREAMING_RING_SAMPLES / (self.channels as usize)
    }

    #[must_use]
    pub fn buffered_frames(&self) -> usize {
        let rd = self.read_cursor_frames.floor().max(0.0) as u64;
        self.write_frames.saturating_sub(rd) as usize
    }

    #[must_use]
    pub fn free_frames(&self) -> usize {
        // Reserve 4 history frames behind `read_cursor_frames` for 4-point Hermite cubic taps.
        self.ring_frame_capacity()
            .saturating_sub(4)
            .saturating_sub(self.buffered_frames())
    }

    #[must_use]
    pub fn is_finished(&self) -> bool {
        self.eof_reached && self.buffered_frames() == 0
    }

    pub fn mark_end_of_stream(&mut self) {
        self.eof_reached = true;
    }

    pub fn reset(&mut self) {
        self.ring.fill(0.0);
        self.write_frames = 0;
        self.read_cursor_frames = 0.0;
        self.eof_reached = false;
    }

    /// Pushes interleaved PCM samples (`1` or `2` channels) into the bounded `32 KiB` ring,
    /// returning the number of frames accepted without overwriting unread audio.
    pub fn push_interleaved_samples(&mut self, samples: &[f32]) -> usize {
        let ch = self.channels as usize;
        let in_frames = (samples.len() / ch).min(self.free_frames());
        let cap_frames = self.ring_frame_capacity();
        for f in 0..in_frames {
            let dst_f = ((self.write_frames + f as u64) as usize) % cap_frames;
            for c in 0..ch {
                self.ring[dst_f * ch + c] = samples[f * ch + c];
            }
        }
        self.write_frames += in_frames as u64;
        in_frames
    }

    #[inline]
    fn sample_channel_hermite(&self, abs_frame: f64, ch_idx: usize) -> f32 {
        let ch = self.channels as usize;
        let cap_frames = self.ring_frame_capacity() as i64;
        let base = abs_frame.floor() as i64;
        let frac = (abs_frame - (base as f64)) as f32;
        let max_valid = (self.write_frames as i64).saturating_sub(1).max(0);

        let tap = |off: i64| -> f32 {
            let idx = (base + off).clamp(0, max_valid);
            let slot = idx.rem_euclid(cap_frames) as usize;
            self.ring[slot * ch + ch_idx]
        };
        let ym1 = tap(-1);
        let y0 = tap(0);
        let y1 = tap(1);
        let y2 = tap(2);
        let c0 = y0;
        let c1 = 0.5 * (y1 - ym1);
        let c2 = ym1 - 2.5 * y0 + 2.0 * y1 - 0.5 * y2;
        let c3 = 0.5 * (y2 - ym1) + 1.5 * (y0 - y1);
        ((c3 * frac + c2) * frac + c1) * frac + c0
    }

    /// Top-ups the `32 KiB` ring via `refill_samples(chunk_buf) -> samples_written` on demand and
    /// mixes Hermite-resampled stereo audio into `stereo_out` with zero heap allocations (`AUD-005`, `AUD-006`).
    pub fn mix_streaming_block<F>(&mut self, stereo_out: &mut [f32], mut refill_samples: F) -> usize
    where
        F: FnMut(&mut [f32]) -> usize,
    {
        let ch = self.channels as usize;
        let out_frames = stereo_out.len() / 2;
        let step = f64::from(self.pitch_ratio.clamp(0.25, 4.0));
        let gain = db_to_linear(self.gain_db);
        let mut scratch = [0.0_f32; 512];
        let mut mixed_frames = 0usize;

        for fi in 0..out_frames {
            while !self.eof_reached && self.buffered_frames() < 16 && self.free_frames() >= 64 {
                let max_samples = (self.free_frames() * ch).min(scratch.len());
                let got_samples = refill_samples(&mut scratch[..max_samples]);
                let got_frames = got_samples / ch;
                if got_frames == 0 {
                    if !self.looping {
                        self.eof_reached = true;
                    }
                    break;
                }
                let _ = self.push_interleaved_samples(&scratch[..got_frames * ch]);
            }

            if (self.read_cursor_frames + 1.0) > (self.write_frames as f64) {
                break;
            }
            let l = self.sample_channel_hermite(self.read_cursor_frames, 0) * gain;
            let r = if ch == 2 {
                self.sample_channel_hermite(self.read_cursor_frames, 1) * gain
            } else {
                l
            };
            stereo_out[fi * 2] = (stereo_out[fi * 2] + l).clamp(-0.99, 0.99);
            stereo_out[fi * 2 + 1] = (stereo_out[fi * 2 + 1] + r).clamp(-0.99, 0.99);
            self.read_cursor_frames += step;
            mixed_frames += 1;
        }
        mixed_frames
    }
}
