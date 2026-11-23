//! Deterministic Behavior Trees (`BT`) and Infinite-Axis Utility System (`IAUS`) AI brains.

use std::collections::BTreeMap;

use monorok_core::Vec3;
use monorok_ecs::Entity;

/// Typed entry stored in an AI agent's [`Blackboard`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum BlackboardValue {
    Bool(bool),
    Int(i64),
    Float(f32),
    Vec3(Vec3),
    Entity(Entity),
}

/// Deterministic `BTreeMap`-backed agent working memory shared across Behavior Trees & Utility AI.
#[derive(Clone, Debug, Default)]
pub struct Blackboard {
    entries: BTreeMap<String, BlackboardValue>,
}

impl Blackboard {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            entries: BTreeMap::new(),
        }
    }

    pub fn set(&mut self, key: impl Into<String>, value: BlackboardValue) {
        self.entries.insert(key.into(), value);
    }

    #[must_use]
    pub fn get(&self, key: &str) -> Option<BlackboardValue> {
        self.entries.get(key).copied()
    }

    #[must_use]
    pub fn get_bool(&self, key: &str) -> bool {
        matches!(self.entries.get(key), Some(BlackboardValue::Bool(true)))
    }

    #[must_use]
    pub fn get_float(&self, key: &str) -> Option<f32> {
        match self.entries.get(key) {
            Some(BlackboardValue::Float(v)) => Some(*v),
            Some(BlackboardValue::Int(i)) => Some(*i as f32),
            _ => None,
        }
    }

    #[must_use]
    pub fn get_vec3(&self, key: &str) -> Option<Vec3> {
        match self.entries.get(key) {
            Some(BlackboardValue::Vec3(v)) => Some(*v),
            _ => None,
        }
    }
}

/// Tick outcome of evaluating a [`BtNode`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BtStatus {
    Success,
    Failure,
    Running,
}

/// Composable, allocation-free-tick Behavior Tree node hierarchy.
#[derive(Clone, Debug)]
pub enum BtNode {
    Sequence(Vec<Self>),
    Selector(Vec<Self>),
    Parallel {
        require_all_success: bool,
        children: Vec<Self>,
    },
    Inverter(Box<Self>),
    Cooldown {
        duration_secs: f32,
        next_ready_time: f32,
        child: Box<Self>,
    },
    ConditionKeyTrue(String),
    ConditionFloatAtLeast {
        key: String,
        threshold: f32,
    },
    ConditionWithinRange {
        origin_key: String,
        target_key: String,
        max_distance: f32,
    },
    ActionSetKey {
        key: String,
        value: BlackboardValue,
    },
    ActionMoveToward {
        pos_key: String,
        target_key: String,
        speed: f32,
        arrival_radius: f32,
    },
}

impl BtNode {
    /// Evaluates this Behavior Tree node for a single simulation step (`dt`, absolute `now_secs`).
    #[allow(clippy::too_many_lines)]
    pub fn tick(&mut self, blackboard: &mut Blackboard, dt: f32, now_secs: f32) -> BtStatus {
        match self {
            Self::Sequence(children) => {
                for child in children {
                    let status = child.tick(blackboard, dt, now_secs);
                    if status != BtStatus::Success {
                        return status;
                    }
                }
                BtStatus::Success
            }
            Self::Selector(children) => {
                for child in children {
                    let status = child.tick(blackboard, dt, now_secs);
                    if status != BtStatus::Failure {
                        return status;
                    }
                }
                BtStatus::Failure
            }
            Self::Parallel {
                require_all_success,
                children,
            } => {
                let mut successes = 0usize;
                let mut failures = 0usize;
                for child in children.iter_mut() {
                    match child.tick(blackboard, dt, now_secs) {
                        BtStatus::Success => successes += 1,
                        BtStatus::Failure => failures += 1,
                        BtStatus::Running => {}
                    }
                }
                if *require_all_success {
                    if failures > 0 {
                        BtStatus::Failure
                    } else if successes == children.len() {
                        BtStatus::Success
                    } else {
                        BtStatus::Running
                    }
                } else if successes > 0 {
                    BtStatus::Success
                } else if failures == children.len() {
                    BtStatus::Failure
                } else {
                    BtStatus::Running
                }
            }
            Self::Inverter(child) => match child.tick(blackboard, dt, now_secs) {
                BtStatus::Success => BtStatus::Failure,
                BtStatus::Failure => BtStatus::Success,
                BtStatus::Running => BtStatus::Running,
            },
            Self::Cooldown {
                duration_secs,
                next_ready_time,
                child,
            } => {
                if now_secs < *next_ready_time {
                    return BtStatus::Failure;
                }
                let res = child.tick(blackboard, dt, now_secs);
                if res == BtStatus::Success {
                    *next_ready_time = now_secs + duration_secs.max(0.0);
                }
                res
            }
            Self::ConditionKeyTrue(key) => {
                if blackboard.get_bool(key) {
                    BtStatus::Success
                } else {
                    BtStatus::Failure
                }
            }
            Self::ConditionFloatAtLeast { key, threshold } => {
                if blackboard.get_float(key).is_some_and(|v| v >= *threshold) {
                    BtStatus::Success
                } else {
                    BtStatus::Failure
                }
            }
            Self::ConditionWithinRange {
                origin_key,
                target_key,
                max_distance,
            } => {
                let (Some(a), Some(b)) = (
                    blackboard.get_vec3(origin_key),
                    blackboard.get_vec3(target_key),
                ) else {
                    return BtStatus::Failure;
                };
                if (b - a).length_sq() <= (*max_distance) * (*max_distance) {
                    BtStatus::Success
                } else {
                    BtStatus::Failure
                }
            }
            Self::ActionSetKey { key, value } => {
                blackboard.set(key.clone(), *value);
                BtStatus::Success
            }
            Self::ActionMoveToward {
                pos_key,
                target_key,
                speed,
                arrival_radius,
            } => {
                let (Some(pos), Some(target)) = (
                    blackboard.get_vec3(pos_key),
                    blackboard.get_vec3(target_key),
                ) else {
                    return BtStatus::Failure;
                };
                let delta = target - pos;
                let dist = delta.length();
                if dist <= *arrival_radius {
                    return BtStatus::Success;
                }
                let step = (speed.max(0.0) * dt.max(0.0)).min(dist);
                let next_pos = pos + (delta / dist) * step;
                blackboard.set(pos_key.clone(), BlackboardValue::Vec3(next_pos));
                if (target - next_pos).length() <= *arrival_radius {
                    BtStatus::Success
                } else {
                    BtStatus::Running
                }
            }
        }
    }
}

// ============================================================================
// Infinite-Axis Utility System (`IAUS`)
// ============================================================================

/// Response curve mapping normalized `[0.0, 1.0]` consideration input into `[0.0, 1.0]` utility.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ResponseCurve {
    Linear { slope: f32, intercept: f32 },
    Polynomial { exponent: f32, invert: bool },
    Logistic { steepness: f32, midpoint: f32 },
}

impl ResponseCurve {
    #[must_use]
    pub fn evaluate(self, normalized_x: f32) -> f32 {
        let x = normalized_x.clamp(0.0, 1.0);
        let y = match self {
            Self::Linear { slope, intercept } => slope * x + intercept,
            Self::Polynomial { exponent, invert } => {
                let p = x.powf(exponent.max(0.05));
                if invert {
                    1.0 - p
                } else {
                    p
                }
            }
            Self::Logistic {
                steepness,
                midpoint,
            } => 1.0 / (1.0 + (-steepness * (x - midpoint)).exp()),
        };
        y.clamp(0.0, 1.0)
    }
}

/// Single normalized blackboard sensor axis inside a [`UtilityAction`].
#[derive(Clone, Debug)]
pub struct UtilityConsideration {
    pub blackboard_key: String,
    pub min_val: f32,
    pub max_val: f32,
    pub curve: ResponseCurve,
}

impl UtilityConsideration {
    #[must_use]
    pub fn score(&self, blackboard: &Blackboard) -> f32 {
        let raw = blackboard
            .get_float(&self.blackboard_key)
            .unwrap_or(self.min_val);
        let span = (self.max_val - self.min_val).abs().max(1e-6);
        let norm = ((raw - self.min_val) / span).clamp(0.0, 1.0);
        self.curve.evaluate(norm)
    }
}

/// Candidate high-level AI tactic scored by a [`UtilityBrain`].
#[derive(Clone, Debug)]
pub struct UtilityAction {
    pub id: u32,
    pub name: String,
    pub weight: f32,
    pub considerations: Vec<UtilityConsideration>,
}

impl UtilityAction {
    /// Computes the IAUS make-up-value compensated multiplicative score in `[0.0, weight]`.
    #[must_use]
    pub fn evaluate_score(&self, blackboard: &Blackboard) -> f32 {
        if self.considerations.is_empty() {
            return self.weight.max(0.0);
        }
        let mod_factor = 1.0 - (1.0 / (self.considerations.len() as f32));
        let mut combined = 1.0_f32;
        for c in &self.considerations {
            let s = c.score(blackboard);
            let make_up = (1.0 - s) * mod_factor;
            combined *= s + make_up * s;
            if combined <= 1e-6 {
                return 0.0;
            }
        }
        combined * self.weight.max(0.0)
    }
}

/// Evaluates candidate [`UtilityAction`]s and selects the highest-scoring action deterministically.
#[derive(Clone, Debug, Default)]
pub struct UtilityBrain {
    pub actions: Vec<UtilityAction>,
}

impl UtilityBrain {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            actions: Vec::new(),
        }
    }

    pub fn add_action(&mut self, action: UtilityAction) {
        self.actions.push(action);
    }

    /// Returns `(best_action_id, best_score)` breaking ties deterministically by lowest `action.id`.
    #[must_use]
    pub fn select_best_action(&self, blackboard: &Blackboard) -> Option<(u32, f32)> {
        let mut best: Option<(u32, f32)> = None;
        for act in &self.actions {
            let score = act.evaluate_score(blackboard);
            let replace = match best {
                None => true,
                Some((prev_id, prev_score)) => {
                    score > prev_score || ((score - prev_score).abs() <= 1e-6 && act.id < prev_id)
                }
            };
            if replace {
                best = Some((act.id, score));
            }
        }
        best
    }
}
