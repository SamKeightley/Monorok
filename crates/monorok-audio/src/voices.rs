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
