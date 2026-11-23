//! Deterministic tick/seconds script timer & coroutine callback scheduler (`SCR-001`, `DET-001`).

use std::collections::BTreeMap;

/// Scheduled delayed or repeating Luau callback entry.
#[derive(Clone, Debug, PartialEq)]
pub struct ScheduledScriptTimer {
    pub id: u64,
    pub remaining_secs: f32,
    pub interval_secs: Option<f32>,
    pub callback_fn: String,
}

/// Deterministic `BTreeMap`-ordered timer scheduler for gameplay scripts (`task.delay` / `task.every`).
#[derive(Clone, Debug, Default)]
pub struct ScriptTimerScheduler {
    next_id: u64,
    timers: BTreeMap<u64, ScheduledScriptTimer>,
}

impl ScriptTimerScheduler {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            next_id: 1,
            timers: BTreeMap::new(),
        }
    }

    pub fn schedule_once(&mut self, delay_secs: f32, callback_fn: impl Into<String>) -> u64 {
        let id = self.next_id;
        self.next_id += 1;
        self.timers.insert(
            id,
            ScheduledScriptTimer {
                id,
                remaining_secs: delay_secs.max(0.0),
                interval_secs: None,
                callback_fn: callback_fn.into(),
            },
        );
        id
    }

    pub fn schedule_repeating(
        &mut self,
        interval_secs: f32,
        callback_fn: impl Into<String>,
    ) -> u64 {
        let id = self.next_id;
        self.next_id += 1;
        let iv = interval_secs.max(1e-3);
        self.timers.insert(
            id,
            ScheduledScriptTimer {
                id,
                remaining_secs: iv,
                interval_secs: Some(iv),
                callback_fn: callback_fn.into(),
            },
        );
        id
    }

    pub fn cancel(&mut self, id: u64) -> bool {
        self.timers.remove(&id).is_some()
    }

    #[must_use]
    pub fn active_count(&self) -> usize {
        self.timers.len()
    }

    /// Advances all active timers by `dt_secs` and returns callback names ready to fire in canonical ID order.
    pub fn tick_and_collect_due(&mut self, dt_secs: f32) -> Vec<String> {
        let dt = dt_secs.max(0.0);
        let mut fired = Vec::new();
        let mut expired_ids = Vec::new();

        for (&id, timer) in &mut self.timers {
            timer.remaining_secs -= dt;
            if timer.remaining_secs <= 1e-6 {
                fired.push(timer.callback_fn.clone());
                if let Some(iv) = timer.interval_secs {
                    timer.remaining_secs += iv;
                } else {
                    expired_ids.push(id);
                }
            }
        }
        for id in expired_ids {
            self.timers.remove(&id);
        }
        fired
    }
}
