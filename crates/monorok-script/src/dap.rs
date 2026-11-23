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

/// Non-blocking `std::net::TcpListener` Debug Adapter Protocol (`DAP`) server framing
/// `Content-Length` JSON-RPC 2.0 messages for live VS Code / IDE attachment (`SCR-008`).
#[derive(Debug)]
pub struct DapTcpServer {
    listener: std::net::TcpListener,
    client: Option<std::net::TcpStream>,
    recv_buf: Vec<u8>,
}

impl DapTcpServer {
    /// Binds a non-blocking local TCP DAP endpoint (pass `"127.0.0.1:0"` for an ephemeral port).
    ///
    /// # Errors
    /// Returns [`std::io::Error`] if binding or non-blocking configuration fails.
    pub fn bind(addr: &str) -> std::io::Result<Self> {
        let listener = std::net::TcpListener::bind(addr)?;
        listener.set_nonblocking(true)?;
        Ok(Self {
            listener,
            client: None,
            recv_buf: Vec::new(),
        })
    }

    /// Returns the bound local `SocketAddr` (useful when bound to port `0`).
    ///
    /// # Errors
    /// Returns [`std::io::Error`] if querying the socket address fails.
    pub fn local_addr(&self) -> std::io::Result<std::net::SocketAddr> {
        self.listener.local_addr()
    }

    /// Encodes a JSON body with standard DAP `Content-Length: N\r\n\r\n` framing.
    #[must_use]
    pub fn encode_dap_frame(json_body: &str) -> Vec<u8> {
        format!("Content-Length: {}\r\n\r\n{json_body}", json_body.len()).into_bytes()
    }

    /// Polls for incoming IDE connections and processes any complete `Content-Length` DAP commands
    /// against `session`, writing framed JSON responses back to the connected client.
    pub fn poll_and_service(&mut self, session: &mut DapDebugSession) -> usize {
        use std::io::{Read, Write};

        if self.client.is_none() {
            if let Ok((stream, _)) = self.listener.accept() {
                let _ = stream.set_nonblocking(true);
                self.client = Some(stream);
            }
        }
        let Some(stream) = self.client.as_mut() else {
            return 0;
        };

        let mut scratch = [0u8; 2048];
        match stream.read(&mut scratch) {
            Ok(0) => {
                self.client = None;
                self.recv_buf.clear();
                return 0;
            }
            Ok(n) => self.recv_buf.extend_from_slice(&scratch[..n]),
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {}
            Err(_) => {
                self.client = None;
                self.recv_buf.clear();
                return 0;
            }
        }

        let mut handled = 0usize;
        while let Some(body) = try_pop_dap_frame(&mut self.recv_buf) {
            let reply = handle_dap_json_command(&body, session);
            let framed = Self::encode_dap_frame(&reply);
            let _ = stream.write_all(&framed);
            handled += 1;
        }
        handled
    }
}

fn try_pop_dap_frame(buf: &mut Vec<u8>) -> Option<String> {
    let header_end = buf.windows(4).position(|w| w == b"\r\n\r\n")?;
    let header_str = std::str::from_utf8(&buf[..header_end]).ok()?;
    let mut content_len: Option<usize> = None;
    for line in header_str.lines() {
        if let Some(rest) = line.strip_prefix("Content-Length:") {
            content_len = rest.trim().parse::<usize>().ok();
        }
    }
    let len = content_len?;
    let total = header_end + 4 + len;
    if buf.len() < total {
        return None;
    }
    let body = String::from_utf8_lossy(&buf[header_end + 4..total]).into_owned();
    buf.drain(..total);
    Some(body)
}

fn extract_json_str_field<'a>(json: &'a str, key: &str) -> Option<&'a str> {
    let pat = format!("\"{key}\":\"");
    let start = json.find(&pat)? + pat.len();
    let end = json[start..].find('"')? + start;
    Some(&json[start..end])
}

fn extract_json_u32_field(json: &str, key: &str) -> Option<u32> {
    let pat = format!("\"{key}\":");
    let start = json.find(&pat)? + pat.len();
    let digits: String = json[start..]
        .chars()
        .skip_while(|c| c.is_whitespace())
        .take_while(char::is_ascii_digit)
        .collect();
    digits.parse::<u32>().ok()
}

fn handle_dap_json_command(json: &str, session: &mut DapDebugSession) -> String {
    let cmd = extract_json_str_field(json, "command").unwrap_or("unknown");
    match cmd {
        "initialize" => {
            "{\"type\":\"response\",\"command\":\"initialize\",\"success\":true,\"body\":{\"supportsConfigurationDoneRequest\":true}}".to_string()
        }
        "setBreakpoints" => {
            let file = extract_json_str_field(json, "path").unwrap_or("main.luau");
            let line = extract_json_u32_field(json, "line").unwrap_or(1);
            session.set_breakpoint(file, line);
            format!(
                "{{\"type\":\"response\",\"command\":\"setBreakpoints\",\"success\":true,\"body\":{{\"breakpoints\":[{{\"verified\":true,\"line\":{line}}}]}}}}"
            )
        }
        "continue" => {
            session.resume_continue();
            "{\"type\":\"response\",\"command\":\"continue\",\"success\":true}".to_string()
        }
        "next" => {
            session.request_step_over();
            "{\"type\":\"response\",\"command\":\"next\",\"success\":true}".to_string()
        }
        "stepIn" => {
            session.request_step_in();
            "{\"type\":\"response\",\"command\":\"stepIn\",\"success\":true}".to_string()
        }
        "evaluate" => {
            let expr = extract_json_str_field(json, "expression").unwrap_or("");
            let val = session.evaluate_watch(expr).unwrap_or("nil");
            let escaped = val.replace('"', "'");
            format!(
                "{{\"type\":\"response\",\"command\":\"evaluate\",\"success\":true,\"body\":{{\"result\":\"{escaped}\"}}}}"
            )
        }
        _ => format!("{{\"type\":\"response\",\"command\":\"{cmd}\",\"success\":true}}"),
    }
}
