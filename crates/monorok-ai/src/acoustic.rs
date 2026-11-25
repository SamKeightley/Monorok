//! Portal-Diffracted Acoustic AI Perception (`Thief` / `Alien: Isolation` stealth sensor, `AI-005`).
//!
//! Evaluates gameplay sound stimuli (player footsteps, sonar claps, physics orb collisions,
//! bulkhead doors) through the exact same [`monorok_audio::AcousticPortalGraph`] heard by the
//! player:
//! - Computes perceived loudness in `dB SPL` around corridor corners, attenuated by UTD bend angles
//!   and sealed doors/walls.
//! - Directs `Suspicious` agents to investigate the **open tunnel mouth** (`apparent_portal_pos`)
//!   first before hunting upstream along the `NavMesh` toward `true_source_pos`.

use monorok_audio::{AcousticMaterial, AcousticPortalGraph};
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

/// World-space sound event emitted into AI perception (`AI-005`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AcousticStimulus {
    pub source_pos: Vec3,
    /// Source sound pressure level at `1 m` (`dB SPL`, e.g. `46 dB` crouch step, `68 dB` sprint step, `86 dB` sonar clap).
    pub source_power_db: f32,
    pub kind: AcousticStimulusKind,
    pub barrier_material: AcousticMaterial,
}

impl AcousticStimulus {
    #[must_use]
    pub const fn new(source_pos: Vec3, source_power_db: f32, kind: AcousticStimulusKind) -> Self {
        Self {
            source_pos,
            source_power_db,
            kind,
            barrier_material: AcousticMaterial::Stone,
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
    pub portal_hops: u8,
    pub sealed: bool,
    pub arrival_delay_ms: f32,
}

/// Stateful portal-diffracted hearing sensor for stealth/tactical AI agents (`AI-005`).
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

    /// Evaluates `stimulus` from `stimulus.source_pos` to `agent_pos` through `graph` and updates
    /// suspicion, alert state, and investigation target if audible!
    pub fn ingest_stimulus<F>(
        &mut self,
        agent_pos: Vec3,
        agent_right: Vec3,
        stimulus: &AcousticStimulus,
        graph: &mut AcousticPortalGraph,
        ray_blocked: F,
    ) -> Option<HeardSoundReport>
    where
        F: Fn(Vec3, Vec3) -> bool,
    {
        let prop = graph.solve_propagation_with_material(
            agent_pos,
            agent_right,
            stimulus.source_pos,
            stimulus.barrier_material,
            ray_blocked,
        );

        let dist_loss_db = 20.0 * (1.0 + prop.path_distance_m * 0.42).log10();
        let diff_loss_db = -20.0 * prop.dry_transmission_gain.max(0.02).log10();
        let sealed_penalty_db = if prop.sealed { 22.0 } else { 0.0 };
        let perceived_db =
            stimulus.source_power_db - dist_loss_db - diff_loss_db - sealed_penalty_db;

        if perceived_db < self.hearing_threshold_db {
            return None;
        }

        // Identify the open portal mouth closest to the AI (`waypoints[len - 2]`) when diffracted!
        let portal_mouth = if prop.portal_hops > 0 && prop.waypoints.len() >= 3 {
            prop.waypoints[prop.waypoints.len() - 2]
        } else {
            stimulus.source_pos
        };

        let delta_db = (perceived_db - self.hearing_threshold_db).max(0.0);
        let impulse = (0.18 + delta_db / 34.0).clamp(0.18, 1.0);
        self.suspicion = (self.suspicion + impulse).clamp(0.0, 1.0);
        if perceived_db >= self.hunt_threshold_db {
            self.suspicion = self.suspicion.max(0.82);
        }

        self.last_perceived_db = perceived_db;
        self.last_portal_hops = prop.portal_hops;
        self.last_true_source = Some(stimulus.source_pos);
        self.refresh_state_from_suspicion(portal_mouth, stimulus.source_pos);

        Some(HeardSoundReport {
            perceived_db,
            investigate_portal_pos: portal_mouth,
            true_source_pos: stimulus.source_pos,
            portal_hops: prop.portal_hops,
            sealed: prop.sealed,
            arrival_delay_ms: prop.arrival_delay_ms,
        })
    }

    fn refresh_state_from_suspicion(&mut self, portal_mouth: Vec3, true_source: Vec3) {
        if self.suspicion >= 0.72 {
            self.alert_state = AiAlertState::Hunting;
            self.investigate_target = Some(true_source);
        } else if self.suspicion >= 0.22 {
            self.alert_state = AiAlertState::Suspicious;
            // In `Suspicious`, investigate the tunnel mouth where the diffracted wave emerged!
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
