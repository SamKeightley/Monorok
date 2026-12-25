#![forbid(unsafe_code)]
//! `monorok-replay`: Deterministic input stream recorder, 64-bit FNV-1a simulation state digest
//! verifier, and always-on `< 512 KiB` `.mrkflight` time-travel flight recorder (`DET-006`).

pub mod counterfactual;
pub mod flight_recorder;

pub use counterfactual::{
    parallel_ddmin, CounterfactualInputAtom, CounterfactualMinimizer, CounterfactualReport,
    KinematicFlightInvariant,
};
pub use flight_recorder::{
    encode_mrkflight_slice, CompactEntityPose, FlightAnchorKeyframe, FlightBreadcrumb,
    FlightDecodeError, FlightInspectionSummary, FlightScrubber, FlightTickRecord,
    HolographicFlightRecorder, MAX_MRKFLIGHT_BYTES, MAX_MRKFLIGHT_UNCOMPRESSED_BYTES,
    MAX_RECONSTRUCTED_AXIS_ENTRIES, MRKFLIGHT_MAGIC, MRKFLIGHT_VERSION,
};

use std::error::Error;
use std::fmt;

use monorok_core::Fnv64Hasher;
use monorok_input::DeterministicInputFrame;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReplayFrameRecord {
    pub input: DeterministicInputFrame,
    pub world_state_hash: u64,
}

/// Actionable replay verification error (`GEN-010`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReplayError {
    MissingTick {
        tick: u64,
    },
    DigestMismatch {
        tick: u64,
        expected: u64,
        actual: u64,
    },
}

impl fmt::Display for ReplayError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingTick { tick } => {
                write!(f, "replay journal has no recorded frame at tick {tick}")
            }
            Self::DigestMismatch {
                tick,
                expected,
                actual,
            } => write!(
                f,
                "deterministic replay divergence at tick {tick}: expected 0x{expected:016X}, got 0x{actual:016X}"
            ),
        }
    }
}

impl Error for ReplayError {}

/// Deterministic input & state-hash journal for reproducible multi-platform replays.
#[derive(Clone, Debug, Default)]
pub struct ReplayLog {
    pub seed: u32,
    frames: Vec<ReplayFrameRecord>,
}

impl ReplayLog {
    #[must_use]
    pub const fn new(seed: u32) -> Self {
        Self {
            seed,
            frames: Vec::new(),
        }
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.frames.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.frames.is_empty()
    }

    pub fn record_frame(&mut self, input: DeterministicInputFrame, world_state_hash: u64) {
        self.frames.push(ReplayFrameRecord {
            input,
            world_state_hash,
        });
    }

    #[must_use]
    pub fn frame_at(&self, tick: u64) -> Option<&ReplayFrameRecord> {
        self.frames.iter().find(|f| f.input.tick == tick)
    }

    /// Verifies that a re-simulated frame produced the exact same 64-bit FNV-1a state digest.
    ///
    /// # Errors
    /// Returns [`ReplayError::MissingTick`] or [`ReplayError::DigestMismatch`] on divergence.
    pub fn verify_frame_digest(&self, tick: u64, actual_hash: u64) -> Result<(), ReplayError> {
        let record = self
            .frame_at(tick)
            .ok_or(ReplayError::MissingTick { tick })?;
        if record.world_state_hash != actual_hash {
            return Err(ReplayError::DigestMismatch {
                tick,
                expected: record.world_state_hash,
                actual: actual_hash,
            });
        }
        Ok(())
    }

    /// Computes a single master 64-bit FNV-1a checksum across the entire recorded session.
    #[must_use]
    pub fn session_digest(&self) -> u64 {
        let mut hasher = Fnv64Hasher::new();
        hasher.write_u32(self.seed);
        hasher.write_u64(self.frames.len() as u64);
        for rec in &self.frames {
            hasher.write_u64(rec.input.tick);
            for (&action_id, &val_milli) in &rec.input.values_milli {
                hasher.write_u32(u32::from(action_id.0));
                hasher.write_i32(i32::from(val_milli));
            }
            hasher.write_u64(rec.world_state_hash);
        }
        hasher.finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use monorok_input::ActionId;
    use std::collections::{BTreeMap, BTreeSet};

    #[test]
    fn replay_log_detects_any_divergent_frame_digest() {
        let mut log = ReplayLog::new(0x4D4F_4E4F);
        let mut values = BTreeMap::new();
        values.insert(ActionId(1), 1000);
        log.record_frame(
            DeterministicInputFrame {
                tick: 0,
                values_milli: values,
                just_pressed_actions: BTreeSet::new(),
                just_released_actions: BTreeSet::new(),
            },
            0xABCD_1234_5678_90EF,
        );

        assert_eq!(log.verify_frame_digest(0, 0xABCD_1234_5678_90EF), Ok(()));
        assert_eq!(
            log.verify_frame_digest(0, 0xDEAD_BEEF),
            Err(ReplayError::DigestMismatch {
                tick: 0,
                expected: 0xABCD_1234_5678_90EF,
                actual: 0xDEAD_BEEF,
            })
        );
    }

    #[test]
    fn session_digest_changes_when_seed_or_world_state_hash_changes() {
        let make_frame = || {
            let mut values = BTreeMap::new();
            values.insert(ActionId(1), 1000);
            DeterministicInputFrame {
                tick: 0,
                values_milli: values,
                just_pressed_actions: BTreeSet::new(),
                just_released_actions: BTreeSet::new(),
            }
        };

        let mut base = ReplayLog::new(0x4D4F_4E4F);
        base.record_frame(make_frame(), 0xABCD_1234_5678_90EF);

        let mut same = ReplayLog::new(0x4D4F_4E4F);
        same.record_frame(make_frame(), 0xABCD_1234_5678_90EF);
        assert_eq!(base.session_digest(), same.session_digest());

        // Kills M19: mutating `seed` must alter `session_digest()`.
        let mut diff_seed = ReplayLog::new(0x4D4F_4E50);
        diff_seed.record_frame(make_frame(), 0xABCD_1234_5678_90EF);
        assert_ne!(base.session_digest(), diff_seed.session_digest());

        // Kills M20: mutating `world_state_hash` must alter `session_digest()`.
        let mut diff_hash = ReplayLog::new(0x4D4F_4E4F);
        diff_hash.record_frame(make_frame(), 0xABCD_1234_5678_90EE);
        assert_ne!(base.session_digest(), diff_hash.session_digest());
    }
}
