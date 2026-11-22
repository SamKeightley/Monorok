//! Debug Adapter Protocol (`DAP`) session state for interactive VS Code Luau debugging (`SCR-008`).
//!
//! Supports line breakpoints, `StepIn` / `StepOver` / `Continue` execution modes, call-stack
//! trace capture, local & `state.*` watch evaluation, and JSON-RPC 2.0 DAP event formatting.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

/// Execution control state of an attached [`DapDebugSession`] (`SCR-008`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DapStepMode {
    Continue,
    StepIn,
    StepOver { target_depth: usize },
}

/// Single stack frame captured when the VM hits a breakpoint or step boundary (`SCR-008`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DapStackFrame {
    pub function: String,
    pub file: String,
    pub line: u32,
}

/// Snapshot of VM state captured at a breakpoint or step pause (`SCR-008`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DapPauseSnapshot {
    pub reason: &'static str,
    pub file: String,
    pub line: u32,
    pub stack: Vec<DapStackFrame>,
    pub locals: BTreeMap<String, String>,
    pub state_vars: BTreeMap<String, String>,
}

/// Interactive DAP debugger attachable to [`crate::LuauVm`] (`SCR-008`).
#[derive(Clone, Debug)]
pub struct DapDebugSession {
    breakpoints: BTreeMap<String, BTreeSet<u32>>,
    mode: DapStepMode,
    call_stack: Vec<DapStackFrame>,
    last_pause: Option<DapPauseSnapshot>,
    seq: u64,
}

impl Default for DapDebugSession {
    fn default() -> Self {
        Self::new()
    }
}

impl DapDebugSession {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            breakpoints: BTreeMap::new(),
            mode: DapStepMode::Continue,
            call_stack: Vec::new(),
            last_pause: None,
            seq: 1,
        }
    }

    pub fn set_breakpoint(&mut self, file: impl Into<String>, line: u32) {
        self.breakpoints
            .entry(file.into())
            .or_default()
            .insert(line);
    }

    pub fn clear_breakpoint(&mut self, file: &str, line: u32) {
        if let Some(lines) = self.breakpoints.get_mut(file) {
            lines.remove(&line);
        }
    }

    pub fn resume_continue(&mut self) {
        self.mode = DapStepMode::Continue;
        self.last_pause = None;
    }

    pub fn request_step_in(&mut self) {
        self.mode = DapStepMode::StepIn;
        self.last_pause = None;
    }

    pub fn request_step_over(&mut self) {
        let depth = self.call_stack.len().max(1);
        self.mode = DapStepMode::StepOver {
            target_depth: depth,
        };
        self.last_pause = None;
    }

    #[must_use]
    pub const fn is_paused(&self) -> bool {
        self.last_pause.is_some()
    }

    #[must_use]
    pub const fn last_pause(&self) -> Option<&DapPauseSnapshot> {
        self.last_pause.as_ref()
    }

    pub(crate) fn push_frame(&mut self, function: &str, file: &str, line: u32) {
        self.call_stack.push(DapStackFrame {
            function: function.to_string(),
            file: file.to_string(),
            line,
        });
    }

    pub(crate) fn pop_frame(&mut self) {
        let _ = self.call_stack.pop();
    }

    pub(crate) fn check_statement_trap(
        &mut self,
        file: &str,
        line: u32,
        locals: &BTreeMap<String, crate::LuauValue>,
        state_vars: &BTreeMap<String, crate::LuauValue>,
    ) -> bool {
        if let Some(top) = self.call_stack.last_mut() {
            top.line = line;
        }
        let hit_bp = self
            .breakpoints
            .get(file)
            .is_some_and(|set| set.contains(&line));
        let reason = if hit_bp {
            Some("breakpoint")
        } else {
            match self.mode {
                DapStepMode::StepIn => Some("step"),
                DapStepMode::StepOver { target_depth } if self.call_stack.len() <= target_depth => {
                    Some("step")
                }
                DapStepMode::Continue | DapStepMode::StepOver { .. } => None,
            }
        };

        let Some(reason) = reason else {
            return false;
        };

        let fmt_map = |m: &BTreeMap<String, crate::LuauValue>| -> BTreeMap<String, String> {
            m.iter()
                .map(|(k, v)| (k.clone(), format!("{v:?}")))
                .collect()
        };
        self.last_pause = Some(DapPauseSnapshot {
            reason,
            file: file.to_string(),
            line,
            stack: self.call_stack.clone(),
            locals: fmt_map(locals),
            state_vars: fmt_map(state_vars),
        });
        true
    }

    /// Evaluates a watch variable against the paused frame's `locals` or `state.<field>` (`SCR-008`).
    #[must_use]
    pub fn evaluate_watch(&self, expression: &str) -> Option<&str> {
        let snap = self.last_pause.as_ref()?;
        if let Some(field) = expression.strip_prefix("state.") {
            snap.state_vars.get(field).map(String::as_str)
        } else {
            snap.locals
                .get(expression)
                .or_else(|| snap.state_vars.get(expression))
                .map(String::as_str)
        }
    }

    /// Serializes a Debug Adapter Protocol `"stopped"` JSON message ready for IDE transport (`SCR-008`).
    #[must_use]
    pub fn format_dap_stopped_event(&mut self) -> Option<String> {
        let snap = self.last_pause.as_ref()?;
        let seq = self.seq;
        self.seq += 1;
        let mut out = String::new();
        let _ = write!(
            out,
            "{{\"seq\":{seq},\"type\":\"event\",\"event\":\"stopped\",\"body\":{{\"reason\":\"{}\",\"source\":\"{}\",\"line\":{},\"threadId\":1}}}}",
            snap.reason, snap.file, snap.line
        );
        Some(out)
    }
}
