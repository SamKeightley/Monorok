//! Acoustic AI perception (`Thief` / `Alien: Isolation` stealth sensor, `AI-005`).
//!
//! Propagation (portal graphs, wall materials, occlusion) stays with the caller. This sensor
//! consumes a plain [`HeardEvent`]: apparent position, stimulus kind, and perceived loudness.
//! `Suspicious` agents investigate that apparent position first; once suspicion crosses the hunt
//! threshold they move on the true source.

use monorok_core::Vec3;

use crate::{Blackboard, BlackboardValue};

/// Category of world sound event evaluated by [`AcousticAiSensor`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AcousticStimulusKind {
    Footstep,
    SonarClap,
    PhysicsImpact,
    DoorMechanism,
    AlertCall,
}

/// World-space sound emission described with plain data (`AI-005`).
///
/// This is not a propagated percept. Build a [`HeardEvent`] (or call [`Self::to_heard_event`])
/// after the caller has decided how loud the agent actually is.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AcousticStimulus {
    pub source_pos: Vec3,
    /// Sound pressure level associated with the emission (`dB SPL`).
    /// [`Self::to_heard_event`] copies this straight into perceived loudness, with no distance loss.
    pub source_power_db: f32,
    pub kind: AcousticStimulusKind,
}

impl AcousticStimulus {
    #[must_use]
    pub const fn new(source_pos: Vec3, source_power_db: f32, kind: AcousticStimulusKind) -> Self {
        Self {
            source_pos,
            source_power_db,
            kind,
        }
    }

    /// Direct percept at [`Self::source_pos`]. `source_power_db` is used as perceived loudness.
    #[must_use]
    pub const fn to_heard_event(self) -> HeardEvent {
        HeardEvent::new(self.source_pos, self.kind, self.source_power_db)
    }
}

/// Plain percept the caller fills in after acoustic propagation.
///
/// `position` is where the sound appears to emerge (a portal mouth, or the emitter when the path
/// is direct). `loudness_db` is perceived level at the agent's ears, not source power.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HeardEvent {
    pub position: Vec3,
    /// Emitter position. [`HeardEvent::new`] sets this equal to [`Self::position`].
    pub true_source: Vec3,
    pub kind: AcousticStimulusKind,
    /// Perceived loudness at the agent (`dB SPL`).
    pub loudness_db: f32,
    /// Intermediate apertures the caller says the sound crossed. `0` means a direct path.
    pub portal_hops: u8,
    /// Caller flag: no open path remains (sealed door or solid wall).
    pub sealed: bool,
    /// Propagation delay the caller measured, in milliseconds.
    pub arrival_delay_ms: f32,
}

impl HeardEvent {
    #[must_use]
    pub const fn new(position: Vec3, kind: AcousticStimulusKind, loudness_db: f32) -> Self {
        Self {
            position,
            true_source: position,
            kind,
            loudness_db,
            portal_hops: 0,
            sealed: false,
            arrival_delay_ms: 0.0,
        }
    }
}

/// High-level stealth investigation state driven by [`AcousticAiSensor`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum AiAlertState {
    #[default]
    Patrol = 0,
    Suspicious = 1,
    Hunting = 2,
}

impl AiAlertState {
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Patrol => "PATROL",
            Self::Suspicious => "SUSPICIOUS",
            Self::Hunting => "HUNTING",
        }
    }
}

/// Detailed telemetry for a single audible stimulus perceived by an AI agent.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HeardSoundReport {
    pub perceived_db: f32,
    /// Tunnel mouth or direct point where the AI hears the sound emerging.
    pub investigate_portal_pos: Vec3,
    pub true_source_pos: Vec3,
    pub kind: AcousticStimulusKind,
    pub portal_hops: u8,
    pub sealed: bool,
    pub arrival_delay_ms: f32,
}

/// Stateful hearing sensor for stealth/tactical AI agents (`AI-005`).
#[derive(Clone, Debug)]
pub struct AcousticAiSensor {
    /// Minimum `dB SPL` required at the agent's ears to register above ambient floor (`default: 30.0 dB`).
    pub hearing_threshold_db: f32,
    /// Instantaneous `dB SPL` at the agent's ears that immediately triggers [`AiAlertState::Hunting`].
    pub hunt_threshold_db: f32,
    /// Normalized suspicion accumulator in `[0.0, 1.0]`.
    pub suspicion: f32,
    pub suspicion_decay_per_sec: f32,
    pub alert_state: AiAlertState,
    pub investigate_target: Option<Vec3>,
    pub last_true_source: Option<Vec3>,
    pub last_perceived_db: f32,
    pub last_portal_hops: u8,
}

impl Default for AcousticAiSensor {
    fn default() -> Self {
        Self {
            hearing_threshold_db: 30.0,
            hunt_threshold_db: 56.0,
            suspicion: 0.0,
            suspicion_decay_per_sec: 0.14,
            alert_state: AiAlertState::Patrol,
            investigate_target: None,
            last_true_source: None,
            last_perceived_db: 0.0,
            last_portal_hops: 0,
        }
    }
}

impl AcousticAiSensor {
    #[must_use]
    pub fn new(hearing_threshold_db: f32, hunt_threshold_db: f32) -> Self {
        Self {
            hearing_threshold_db,
            hunt_threshold_db,
            ..Self::default()
        }
    }

    /// Updates suspicion, alert state, and the investigation target from a caller-filled `event`.
    ///
    /// Events quieter than [`Self::hearing_threshold_db`] are ignored and leave state unchanged.
    /// When `portal_hops > 0`, a `Suspicious` agent investigates `event.position`; a `Hunting`
    /// agent investigates `event.true_source`.
    #[must_use]
    pub fn ingest_stimulus(&mut self, event: &HeardEvent) -> Option<HeardSoundReport> {
        if event.loudness_db < self.hearing_threshold_db {
            return None;
        }

        let apparent = if event.portal_hops > 0 {
            event.position
        } else {
            event.true_source
        };

        let delta_db = (event.loudness_db - self.hearing_threshold_db).max(0.0);
        let impulse = (0.18 + delta_db / 34.0).clamp(0.18, 1.0);
        self.suspicion = (self.suspicion + impulse).clamp(0.0, 1.0);
        if event.loudness_db >= self.hunt_threshold_db {
            self.suspicion = self.suspicion.max(0.82);
        }

        self.last_perceived_db = event.loudness_db;
        self.last_portal_hops = event.portal_hops;
        self.last_true_source = Some(event.true_source);
        self.refresh_state_from_suspicion(apparent, event.true_source);

        Some(HeardSoundReport {
            perceived_db: event.loudness_db,
            investigate_portal_pos: apparent,
            true_source_pos: event.true_source,
            kind: event.kind,
            portal_hops: event.portal_hops,
            sealed: event.sealed,
            arrival_delay_ms: event.arrival_delay_ms,
        })
    }

    fn refresh_state_from_suspicion(&mut self, portal_mouth: Vec3, true_source: Vec3) {
        if self.suspicion >= 0.72 {
            self.alert_state = AiAlertState::Hunting;
            self.investigate_target = Some(true_source);
        } else if self.suspicion >= 0.22 {
            self.alert_state = AiAlertState::Suspicious;
            // In `Suspicious`, investigate the point where the sound emerged.
            self.investigate_target = Some(portal_mouth);
        } else {
            self.alert_state = AiAlertState::Patrol;
            self.investigate_target = None;
        }
    }

    /// Decays suspicion over time (`dt_sec`) and transitions back from `Hunting -> Suspicious -> Patrol`.
    pub fn step_decay(&mut self, dt_sec: f32) {
        if dt_sec <= 0.0 {
            return;
        }
        self.suspicion = (self.suspicion - self.suspicion_decay_per_sec * dt_sec).max(0.0);
        if self.suspicion < 0.22 {
            self.alert_state = AiAlertState::Patrol;
            self.investigate_target = None;
            self.last_perceived_db *= (-dt_sec * 3.0).exp();
        } else if self.suspicion < 0.72 && self.alert_state == AiAlertState::Hunting {
            self.alert_state = AiAlertState::Suspicious;
        }
    }

    /// Publishes acoustic perception state into a [`Blackboard`] for [`crate::UtilityBrain`] and [`crate::BtNode`].
    pub fn sync_to_blackboard(&self, bb: &mut Blackboard) {
        bb.set("suspicion", BlackboardValue::Float(self.suspicion));
        bb.set(
            "heard_sound_db",
            BlackboardValue::Float(self.last_perceived_db),
        );
        bb.set(
            "is_hunting",
            BlackboardValue::Bool(self.alert_state == AiAlertState::Hunting),
        );
        if let Some(target) = self.investigate_target {
            bb.set("investigate_target", BlackboardValue::Vec3(target));
        }
    }
}
