//! GGPO-style deterministic rollback & fast-forward re-simulation session (`DET-001`..`DET-004`).

use std::collections::{BTreeMap, VecDeque};

use monorok_core::Fnv64Hasher;
use monorok_ecs::{World, WorldSnapshot};
use monorok_input::DeterministicInputFrame;
use monorok_physics::{PhysicsSnapshot, PhysicsWorld};
use monorok_replay::ReplayLog;

/// Minimum future-tick lead window accepted by [`RollbackSession::receive_remote_inputs`].
const MAX_FUTURE_INPUT_TICKS: u64 = 64;

/// Configuration for a [`RollbackSession`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RollbackConfig {
    pub player_count: u8,
    pub max_rollback_ticks: usize,
    pub input_delay_ticks: u64,
}

impl Default for RollbackConfig {
    fn default() -> Self {
        Self {
            player_count: 2,
            max_rollback_ticks: 12,
            input_delay_ticks: 1,
        }
    }
}

/// Peer state-digest mismatch report emitted when two peers diverge on a confirmed tick.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DesyncReport {
    pub tick: u64,
    pub local_digest: u64,
    pub remote_digest: u64,
}

/// Telemetry returned by [`RollbackSession::advance_frame`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RollbackStepOutcome {
    pub simulated_tick: u64,
    pub rolled_back_from: Option<u64>,
    pub resimulated_ticks: u64,
    pub state_digest: u64,
    /// Set when the mispredicted tick was older than the snapshot ring (or missing) and could not
    /// be restored exactly. The step still rewinds from the oldest buffered snapshot when one exists.
    pub hard_desync_tick: Option<u64>,
}

#[derive(Clone, Debug)]
struct SavedRollbackState {
    tick: u64,
    world: WorldSnapshot,
    physics: PhysicsSnapshot,
    digest: u64,
}

/// Deterministic snapshot-ring rollback & input-prediction session over `World` + `PhysicsWorld`.
#[derive(Clone, Debug)]
pub struct RollbackSession {
    pub config: RollbackConfig,
    pub current_tick: u64,
    pub total_rollbacks: u64,
    pub total_resimulated_ticks: u64,
    snapshots: VecDeque<SavedRollbackState>,
    confirmed_inputs: BTreeMap<(u64, u8), DeterministicInputFrame>,
    predicted_inputs: BTreeMap<(u64, u8), DeterministicInputFrame>,
    earliest_mispredicted_tick: Option<u64>,
}

impl RollbackSession {
    #[must_use]
    pub fn new(config: RollbackConfig) -> Self {
        Self {
            config: RollbackConfig {
                player_count: config.player_count.max(1),
                max_rollback_ticks: config.max_rollback_ticks.max(2),
                input_delay_ticks: config.input_delay_ticks,
            },
            current_tick: 0,
            total_rollbacks: 0,
            total_resimulated_ticks: 0,
            snapshots: VecDeque::new(),
            confirmed_inputs: BTreeMap::new(),
            predicted_inputs: BTreeMap::new(),
            earliest_mispredicted_tick: None,
        }
    }

    /// Submits local player input, automatically applying `config.input_delay_ticks` and returning
    /// recent confirmed frames for redundant UDP transmission.
    pub fn submit_local_input(
        &mut self,
        player_id: u8,
        mut frame: DeterministicInputFrame,
        redundant_window: usize,
    ) -> Vec<DeterministicInputFrame> {
        let target_tick = self.current_tick + self.config.input_delay_ticks;
        frame.tick = target_tick;
        self.confirmed_inputs
            .insert((target_tick, player_id), frame);

        let win = redundant_window.clamp(1, 16) as u64;
        let start = target_tick.saturating_sub(win - 1);
        let mut bundle = Vec::new();
        for t in start..=target_tick {
            if let Some(f) = self.confirmed_inputs.get(&(t, player_id)) {
                bundle.push(f.clone());
            }
        }
        bundle
    }

    /// Integrates authoritative remote inputs; marks `earliest_mispredicted_tick` if any past
    /// predicted input differed from the newly received authoritative frame.
    ///
    /// `player_id` must already be the session id (`0..player_count`). Payload ids outside that
    /// range, aged frames older than the retained rollback horizon, and frames beyond the future
    /// acceptance window are rejected without altering state.
    pub fn receive_remote_inputs(&mut self, player_id: u8, frames: &[DeterministicInputFrame]) {
        if player_id >= self.config.player_count {
            return;
        }
        let horizon_oldest = self
            .current_tick
            .saturating_sub(self.config.max_rollback_ticks as u64);
        let oldest_allowed = self
            .snapshots
            .front()
            .map_or(horizon_oldest, |s| s.tick.max(horizon_oldest));
        let max_future = (self.config.max_rollback_ticks as u64).max(MAX_FUTURE_INPUT_TICKS);
        let newest_allowed = self.current_tick.saturating_add(max_future);
        for frame in frames {
            if frame.tick < oldest_allowed || frame.tick > newest_allowed {
                continue;
            }
            let key = (frame.tick, player_id);
            if self.confirmed_inputs.contains_key(&key) {
                continue;
            }
            if frame.tick < self.current_tick {
                let mispredicted = self
                    .predicted_inputs
                    .get(&key)
                    .is_none_or(|pred| !inputs_equivalent(pred, frame));
                if mispredicted {
                    self.earliest_mispredicted_tick = Some(
                        self.earliest_mispredicted_tick
                            .map_or(frame.tick, |prev| prev.min(frame.tick)),
                    );
                }
            }
            self.confirmed_inputs.insert(key, frame.clone());
        }
    }

    fn gather_tick_inputs(&mut self, tick: u64) -> Vec<DeterministicInputFrame> {
        let fallback_oldest = tick.saturating_sub(self.config.max_rollback_ticks as u64 + 2);
        let oldest = self
            .snapshots
            .front()
            .map_or(fallback_oldest, |s| s.tick)
            .min(tick);
        let mut out = Vec::with_capacity(self.config.player_count as usize);
        for pid in 0..self.config.player_count {
            if let Some(conf) = self.confirmed_inputs.get(&(tick, pid)).cloned() {
                self.predicted_inputs.insert((tick, pid), conf.clone());
                out.push(conf);
            } else {
                // Predict by repeating the most recent confirmed or predicted frame for `pid`.
                let mut predicted = (oldest..tick)
                    .rev()
                    .find_map(|prev_t| {
                        self.confirmed_inputs
                            .get(&(prev_t, pid))
                            .or_else(|| self.predicted_inputs.get(&(prev_t, pid)))
                            .cloned()
                    })
                    .unwrap_or_else(|| empty_input_frame(tick));
                predicted.tick = tick;
                predicted.just_pressed_actions.clear();
                predicted.just_released_actions.clear();
                self.predicted_inputs.insert((tick, pid), predicted.clone());
                out.push(predicted);
            }
        }
        out
    }

    fn save_snapshot(&mut self, tick: u64, world: &World, physics: &PhysicsWorld) -> u64 {
        let digest = combined_world_physics_digest(world, physics);
        let entry = SavedRollbackState {
            tick,
            world: world.capture_snapshot(),
            physics: physics.capture_compact_snapshot(),
            digest,
        };
        if let Some(pos) = self.snapshots.iter().position(|s| s.tick == tick) {
            self.snapshots[pos] = entry;
        } else {
            self.snapshots.push_back(entry);
            while self.snapshots.len() > self.config.max_rollback_ticks + 2 {
                self.snapshots.pop_front();
            }
        }
        digest
    }

    /// Approximate total physics snapshot bytes currently retained across the rollback ring.
    #[must_use]
    pub fn approx_physics_ring_bytes(&self) -> usize {
        self.snapshots
            .iter()
            .map(|s| s.physics.approx_heap_bytes())
            .sum()
    }

    /// Executes any required rollback + fast-forward re-simulation, then steps `current_tick`.
    pub fn advance_frame<F>(
        &mut self,
        world: &mut World,
        physics: &mut PhysicsWorld,
        mut simulate_tick: F,
    ) -> RollbackStepOutcome
    where
        F: FnMut(u64, &[DeterministicInputFrame], &mut World, &mut PhysicsWorld),
    {
        if self.snapshots.is_empty() {
            self.save_snapshot(self.current_tick, world, physics);
        }

        let mut rolled_back_from = None;
        let mut resim_ticks = 0u64;
        let mut hard_desync_tick = None;

        if let Some(rb_tick) = self.earliest_mispredicted_tick {
            let (snap_idx, inexact) = self.resolve_rollback_index(rb_tick);
            if let Some(snap_idx) = snap_idx {
                let restore_tick = self.snapshots[snap_idx].tick;
                let saved_world = self.snapshots[snap_idx].world.clone();
                let saved_physics = self.snapshots[snap_idx].physics.clone();
                world.restore_snapshot(saved_world);
                physics.restore_compact_snapshot(saved_physics);
                rolled_back_from = Some(restore_tick);
                if inexact {
                    hard_desync_tick = Some(rb_tick);
                }
                self.earliest_mispredicted_tick = None;
                self.total_rollbacks += 1;

                for t in restore_tick..self.current_tick {
                    let inputs = self.gather_tick_inputs(t);
                    simulate_tick(t, &inputs, world, physics);
                    self.save_snapshot(t + 1, world, physics);
                    resim_ticks += 1;
                }
                self.total_resimulated_ticks += resim_ticks;
            } else {
                hard_desync_tick = Some(rb_tick);
                self.earliest_mispredicted_tick = None;
            }
        }

        let tick = self.current_tick;
        let live_inputs = self.gather_tick_inputs(tick);
        simulate_tick(tick, &live_inputs, world, physics);
        self.current_tick += 1;
        let state_digest = self.save_snapshot(self.current_tick, world, physics);
        self.prune_input_history();

        RollbackStepOutcome {
            simulated_tick: tick,
            rolled_back_from,
            resimulated_ticks: resim_ticks,
            state_digest,
            hard_desync_tick,
        }
    }

    /// Latest snapshot at or before `rb_tick`, or the oldest snapshot when `rb_tick` fell out of the ring.
    /// The bool is `true` when the exact tick was not buffered.
    fn resolve_rollback_index(&self, rb_tick: u64) -> (Option<usize>, bool) {
        if let Some(i) = self.snapshots.iter().position(|s| s.tick == rb_tick) {
            return (Some(i), false);
        }
        if let Some(i) = self.snapshots.iter().rposition(|s| s.tick <= rb_tick) {
            return (Some(i), true);
        }
        if self.snapshots.front().is_some_and(|s| rb_tick < s.tick) {
            return (Some(0), true);
        }
        (None, true)
    }

    fn prune_input_history(&mut self) {
        let Some(oldest) = self.snapshots.front().map(|s| s.tick) else {
            return;
        };
        self.confirmed_inputs.retain(|&(t, _), _| t >= oldest);
        self.predicted_inputs.retain(|&(t, _), _| t >= oldest);
    }

    /// Compares a peer's state digest at `tick` against our saved snapshot ring (`DET-003`).
    ///
    /// # Errors
    /// Returns [`DesyncReport`] if both peers have simulated `tick` with differing digests.
    pub fn verify_peer_digest(&self, tick: u64, remote_digest: u64) -> Result<bool, DesyncReport> {
        let Some(saved) = self.snapshots.iter().find(|s| s.tick == tick) else {
            return Ok(false);
        };
        if saved.digest == remote_digest {
            Ok(true)
        } else {
            Err(DesyncReport {
                tick,
                local_digest: saved.digest,
                remote_digest,
            })
        }
    }

    /// Exports confirmed inputs and saved snapshot digests into a deterministic [`ReplayLog`].
    #[must_use]
    pub fn export_replay_log(&self, seed: u32, player_id: u8) -> ReplayLog {
        let mut log = ReplayLog::new(seed);
        for snap in &self.snapshots {
            if let Some(inp) = self.confirmed_inputs.get(&(snap.tick, player_id)) {
                log.record_frame(inp.clone(), snap.digest);
            }
        }
        log
    }
}

#[must_use]
pub fn combined_world_physics_digest(world: &World, physics: &PhysicsWorld) -> u64 {
    let mut h = Fnv64Hasher::new();
    h.write_u64(world.state_hash());
    h.write_u64(physics.state_hash());
    h.finish()
}

pub use combined_world_physics_digest as combined_world_jolt_digest;

fn inputs_equivalent(a: &DeterministicInputFrame, b: &DeterministicInputFrame) -> bool {
    a.values_milli == b.values_milli
        && a.just_pressed_actions == b.just_pressed_actions
        && a.just_released_actions == b.just_released_actions
}

fn empty_input_frame(tick: u64) -> DeterministicInputFrame {
    DeterministicInputFrame {
        tick,
        values_milli: BTreeMap::new(),
        just_pressed_actions: std::collections::BTreeSet::new(),
        just_released_actions: std::collections::BTreeSet::new(),
    }
}
