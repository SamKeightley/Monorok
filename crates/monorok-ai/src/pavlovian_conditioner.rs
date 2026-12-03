//! Rescorla–Wagner Associative Threat Conditioning & Stimulus Habituation AI (`SPEC.md AI-016`).
//!
//! Eliminates robotic "investigate pebble #50 identically to pebble #1" loops:
//! - **Unreinforced Habituation:** Repeated harmless cues (`pebble_clack`, `wind_shutter`) decay
//!   investigative salience toward zero;
//! - **Rescorla–Wagner Conditioning (`dV_i = alpha_i * beta * (lambda - sum(V_k))`)**: Pairing any
//!   neutral cue (`brass_bell`) with an aversive outcome (`electric_shock`, `explosion`) conditions
//!   a genuine Pavlovian fear/evasion response to the bell alone!

use std::collections::BTreeMap;

/// Behavioral decision evoked when an NPC perceives a cue (`AI-016`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConditionedResponse {
    IgnoreHabituated,
    CuriousInvestigate,
    ConditionedFearEvade,
}

/// Evaluation of a perceived stimulus cue (`AI-016`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StimulusEvaluation {
    pub novelty_salience_01: f32,
    pub associative_threat_v: f32,
    pub response: ConditionedResponse,
}

#[derive(Clone, Copy, Debug)]
struct CueRecord {
    alpha_salience: f32,
    novelty: f32,
    threat_weight_v: f32,
}

/// Rescorla–Wagner associative learning & habituation memory (`AI-016`).
#[derive(Clone, Debug, Default)]
pub struct PavlovianThreatConditioner {
    cues: BTreeMap<u32, CueRecord>,
    pub learning_rate_beta: f32,
    pub fear_threshold: f32,
    pub investigate_novelty_threshold: f32,
}

impl PavlovianThreatConditioner {
    #[must_use]
    pub fn new() -> Self {
        Self {
            cues: BTreeMap::new(),
            learning_rate_beta: 0.65,
            fear_threshold: 0.52,
            investigate_novelty_threshold: 0.32,
        }
    }

    /// Presents simultaneous cues `active_cues` followed by actual outcome `outcome_lambda`
    /// (`0.0` = harmless false alarm -> habituates; `1.0` = lethal trap/ambush -> conditions fear!).
    pub fn observe_trial(&mut self, active_cues: &[u32], outcome_lambda: f32) {
        let lambda = outcome_lambda.clamp(0.0, 1.5);
        for &cid in active_cues {
            self.cues.entry(cid).or_insert(CueRecord {
                alpha_salience: 0.75,
                novelty: 1.0,
                threat_weight_v: 0.0,
            });
        }

        let v_total: f32 = active_cues
            .iter()
            .filter_map(|id| self.cues.get(id))
            .map(|c| c.threat_weight_v)
            .sum();
        let prediction_error = lambda - v_total;

        for &cid in active_cues {
            if let Some(rec) = self.cues.get_mut(&cid) {
                let dv = rec.alpha_salience * self.learning_rate_beta * prediction_error;
                rec.threat_weight_v = (rec.threat_weight_v + dv).clamp(0.0, 1.2);
                if lambda <= 0.02 {
                    // Harmless repetition habituates curiosity exponentially!
                    rec.novelty *= 0.52;
                } else {
                    // Dishabituation on real danger!
                    rec.novelty = 1.0;
                }
            }
        }
    }

    /// Evaluates how the NPC reacts to `cue_id` right now without mutating weights.
    #[must_use]
    pub fn evaluate_cue(&self, cue_id: u32) -> StimulusEvaluation {
        let rec = self.cues.get(&cue_id).copied().unwrap_or(CueRecord {
            alpha_salience: 0.75,
            novelty: 1.0,
            threat_weight_v: 0.0,
        });
        let response = if rec.threat_weight_v >= self.fear_threshold {
            ConditionedResponse::ConditionedFearEvade
        } else if rec.novelty >= self.investigate_novelty_threshold {
            ConditionedResponse::CuriousInvestigate
        } else {
            ConditionedResponse::IgnoreHabituated
        };
        StimulusEvaluation {
            novelty_salience_01: rec.novelty,
            associative_threat_v: rec.threat_weight_v,
            response,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn guards_habituate_to_tossed_pebbles_and_acquire_pavlovian_fear_of_trapped_bell() {
        let mut brain = PavlovianThreatConditioner::new();
        let pebble_cue = 1u32;
        let bell_cue = 2u32;

        // First pebble triggers CuriousInvestigate; after 3 harmless tosses, guard ignores pebble #4!
        assert_eq!(
            brain.evaluate_cue(pebble_cue).response,
            ConditionedResponse::CuriousInvestigate
        );
        for _ in 0..3 {
            brain.observe_trial(&[pebble_cue], 0.0);
        }
        assert_eq!(
            brain.evaluate_cue(pebble_cue).response,
            ConditionedResponse::IgnoreHabituated
        );

        // Pair `bell_cue` with a `1.0` 240 V shock trap twice -> ringing unarmed bell alone triggers FearEvade!
        brain.observe_trial(&[bell_cue], 1.0);
        brain.observe_trial(&[bell_cue], 1.0);
        let bell_eval = brain.evaluate_cue(bell_cue);
        assert_eq!(
            bell_eval.response,
            ConditionedResponse::ConditionedFearEvade
        );
        assert!(bell_eval.associative_threat_v > 0.65);
    }
}
