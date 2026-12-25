//! Shared deterministic GGPO input history, prediction, and misprediction tracking
//! for [`crate::RollbackSession`] and [`crate::CausalIslandRollbackSession`].

use std::collections::{BTreeMap, BTreeSet};

use monorok_input::DeterministicInputFrame;

/// Minimum future-tick lead window accepted when integrating remote player inputs.
const MAX_FUTURE_INPUT_TICKS: u64 = 64;

/// Active rollback-horizon parameters governing input acceptance and prediction lookback.
#[derive(Clone, Copy, Debug)]
pub(crate) struct InputWindow {
    pub(crate) player_count: u8,
    pub(crate) current_tick: u64,
    pub(crate) max_rollback_ticks: usize,
    pub(crate) oldest_snapshot_tick: Option<u64>,
}

/// Deterministic confirmed/predicted input history shared across rollback session implementations.
#[derive(Clone, Debug, Default)]
pub(crate) struct RollbackInputHistory {
    confirmed_inputs: BTreeMap<(u64, u8), DeterministicInputFrame>,
    predicted_inputs: BTreeMap<(u64, u8), DeterministicInputFrame>,
    mispredicted_players_by_tick: BTreeMap<u64, BTreeSet<u8>>,
}

impl RollbackInputHistory {
    #[must_use]
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// Records a local player's frame at `current_tick + input_delay_ticks` and returns up to
    /// `redundant_window.clamp(1, 16)` recent confirmed frames for redundant UDP transmission.
    pub(crate) fn submit_local_input(
        &mut self,
        current_tick: u64,
        input_delay_ticks: u64,
        player_id: u8,
        mut frame: DeterministicInputFrame,
        redundant_window: usize,
    ) -> Vec<DeterministicInputFrame> {
        let target_tick = current_tick + input_delay_ticks;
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

    /// Integrates authoritative remote inputs within `window`, returning the earliest mispredicted
    /// tick discovered in this batch while tracking mispredicted player IDs per tick.
    pub(crate) fn receive_remote_inputs(
        &mut self,
        window: InputWindow,
        player_id: u8,
        frames: &[DeterministicInputFrame],
    ) -> Option<u64> {
        if player_id >= window.player_count {
            return None;
        }
        let horizon_oldest = window
            .current_tick
            .saturating_sub(window.max_rollback_ticks as u64);
        let oldest_allowed = window
            .oldest_snapshot_tick
            .map_or(horizon_oldest, |s| s.max(horizon_oldest));
        let max_future = (window.max_rollback_ticks as u64).max(MAX_FUTURE_INPUT_TICKS);
        let newest_allowed = window.current_tick.saturating_add(max_future);
        let mut earliest: Option<u64> = None;

        for frame in frames {
            if frame.tick < oldest_allowed || frame.tick > newest_allowed {
                continue;
            }
            let key = (frame.tick, player_id);
            if self.confirmed_inputs.contains_key(&key) {
                continue;
            }
            if frame.tick < window.current_tick {
                let mispredicted = self
                    .predicted_inputs
                    .get(&key)
                    .is_none_or(|pred| !inputs_equivalent(pred, frame));
                if mispredicted {
                    self.mispredicted_players_by_tick
                        .entry(frame.tick)
                        .or_default()
                        .insert(player_id);
                    earliest = Some(earliest.map_or(frame.tick, |prev| prev.min(frame.tick)));
                }
            }
            self.confirmed_inputs.insert(key, frame.clone());
        }
        earliest
    }

    #[must_use]
    pub(crate) fn earliest_mispredicted_tick(&self) -> Option<u64> {
        self.mispredicted_players_by_tick.keys().next().copied()
    }

    pub(crate) fn clear_mispredictions(&mut self) {
        self.mispredicted_players_by_tick.clear();
    }

    /// Drains all mispredicted player IDs in `[restore_tick, current_tick)` and drops entries
    /// older than `restore_tick`.
    pub(crate) fn take_mispredicted_players(
        &mut self,
        restore_tick: u64,
        current_tick: u64,
    ) -> BTreeSet<u8> {
        let mut pids = BTreeSet::new();
        self.mispredicted_players_by_tick.retain(|&tick, players| {
            if tick < restore_tick {
                false
            } else if tick < current_tick {
                pids.extend(players.iter().copied());
                false
            } else {
                true
            }
        });
        pids
    }

    /// Resolves confirmed or predicted input frames for every player `0..player_count` at `tick`,
    /// bounding prediction lookback to `oldest..tick`.
    pub(crate) fn gather_tick_inputs(
        &mut self,
        tick: u64,
        player_count: u8,
        max_rollback_ticks: usize,
        oldest_snapshot_tick: Option<u64>,
    ) -> Vec<DeterministicInputFrame> {
        let fallback_oldest = tick.saturating_sub(max_rollback_ticks as u64 + 2);
        let oldest = oldest_snapshot_tick.unwrap_or(fallback_oldest).min(tick);
        let mut out = Vec::with_capacity(usize::from(player_count));
        for pid in 0..player_count {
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

    /// Drops confirmed and predicted input entries strictly older than `oldest_tick`.
    pub(crate) fn prune_before(&mut self, oldest_tick: u64) {
        self.confirmed_inputs.retain(|&(t, _), _| t >= oldest_tick);
        self.predicted_inputs.retain(|&(t, _), _| t >= oldest_tick);
    }

    #[must_use]
    pub(crate) fn confirmed_input(
        &self,
        tick: u64,
        player_id: u8,
    ) -> Option<&DeterministicInputFrame> {
        self.confirmed_inputs.get(&(tick, player_id))
    }
}

fn inputs_equivalent(a: &DeterministicInputFrame, b: &DeterministicInputFrame) -> bool {
    a.values_milli == b.values_milli
        && a.just_pressed_actions == b.just_pressed_actions
        && a.just_released_actions == b.just_released_actions
}

fn empty_input_frame(tick: u64) -> DeterministicInputFrame {
    DeterministicInputFrame {
        tick,
        values_milli: BTreeMap::new(),
        just_pressed_actions: BTreeSet::new(),
        just_released_actions: BTreeSet::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use monorok_input::ActionId;

    fn frame_with_axis(tick: u64, axis: i16, pressed: bool) -> DeterministicInputFrame {
        let mut values_milli = BTreeMap::new();
        values_milli.insert(ActionId(1), axis);
        let mut just_pressed_actions = BTreeSet::new();
        if pressed {
            just_pressed_actions.insert(ActionId(1));
        }
        DeterministicInputFrame {
            tick,
            values_milli,
            just_pressed_actions,
            just_released_actions: BTreeSet::new(),
        }
    }

    #[test]
    fn input_history_predicts_detects_mispredictions_and_prunes() {
        let mut history = RollbackInputHistory::new();
        let bundle = history.submit_local_input(0, 1, 0, frame_with_axis(0, 1000, true), 4);
        assert_eq!(bundle.len(), 1);
        assert_eq!(bundle[0].tick, 1);

        // Tick 0 has no confirmed inputs yet -> predicts empty frames.
        let t0 = history.gather_tick_inputs(0, 2, 8, Some(0));
        assert_eq!(t0.len(), 2);
        assert!(t0[1].values_milli.is_empty());

        // Tick 1 uses confirmed player 0 input; tick 2 repeats axis but clears edge flags.
        let t1 = history.gather_tick_inputs(1, 2, 8, Some(0));
        assert!(t1[0].just_pressed_actions.contains(&ActionId(1)));
        let t2 = history.gather_tick_inputs(2, 2, 8, Some(0));
        assert_eq!(t2[0].values_milli.get(&ActionId(1)), Some(&1000));
        assert!(t2[0].just_pressed_actions.is_empty());

        let window = InputWindow {
            player_count: 2,
            current_tick: 3,
            max_rollback_ticks: 8,
            oldest_snapshot_tick: Some(0),
        };
        // Out-of-range player ID and out-of-window tick are rejected.
        assert_eq!(
            history.receive_remote_inputs(window, 2, &[frame_with_axis(1, -500, false)]),
            None
        );
        assert_eq!(
            history.receive_remote_inputs(window, 1, &[frame_with_axis(500, -500, false)]),
            None
        );
        // Valid past frame differing from prediction triggers misprediction at tick 1.
        assert_eq!(
            history.receive_remote_inputs(window, 1, &[frame_with_axis(1, -500, false)]),
            Some(1)
        );
        assert_eq!(history.earliest_mispredicted_tick(), Some(1));
        assert_eq!(
            history.take_mispredicted_players(1, 3),
            BTreeSet::from([1u8])
        );
        assert_eq!(history.earliest_mispredicted_tick(), None);

        history.prune_before(2);
        assert!(history.confirmed_input(1, 0).is_none());
    }
}
