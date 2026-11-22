//! Zero-overhead CPU/GPU profiling zones, frame-time statistics, and Chrome/Perfetto JSON
//! trace exporter (`PROF-001`..`PROF-004`).

use std::fmt::Write as _;

use crate::SubsystemTag;

/// Recorded CPU or GPU timing span in nanoseconds (`PROF-001`, `PROF-002`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProfileSpan {
    pub name: &'static str,
    pub subsystem: SubsystemTag,
    pub thread_index: u32,
    pub start_ns: u64,
    pub duration_ns: u64,
}

/// Summary frame statistics feeding the in-game diagnostic overlay (`PROF-004`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FrameTelemetrySummary {
    pub frame_count: u64,
    pub avg_frame_ms: f32,
    pub max_frame_ms: f32,
    pub p95_frame_ms: f32,
}

/// Pre-allocated per-frame profiler timeline (`PROF-001`..`PROF-004`).
#[derive(Clone, Debug)]
pub struct Profiler {
    pub enabled: bool,
    spans: Vec<ProfileSpan>,
    frame_durations_ns: Vec<u64>,
    max_history_frames: usize,
}

impl Default for Profiler {
    fn default() -> Self {
        Self::new(true, 240)
    }
}

impl Profiler {
    #[must_use]
    pub fn new(enabled: bool, max_history_frames: usize) -> Self {
        Self {
            enabled,
            spans: Vec::with_capacity(128),
            frame_durations_ns: Vec::with_capacity(max_history_frames.max(1)),
            max_history_frames: max_history_frames.max(1),
        }
    }

    pub fn begin_frame(&mut self) {
        self.spans.clear();
    }

    #[inline]
    pub fn record_span(
        &mut self,
        name: &'static str,
        subsystem: SubsystemTag,
        thread_index: u32,
        start_ns: u64,
        duration_ns: u64,
    ) {
        if !self.enabled {
            return;
        }
        self.spans.push(ProfileSpan {
            name,
            subsystem,
            thread_index,
            start_ns,
            duration_ns,
        });
    }

    pub fn end_frame(&mut self, total_frame_ns: u64) {
        if !self.enabled {
            return;
        }
        if self.frame_durations_ns.len() >= self.max_history_frames {
            self.frame_durations_ns.remove(0);
        }
        self.frame_durations_ns.push(total_frame_ns);
    }

    #[must_use]
    pub fn spans(&self) -> &[ProfileSpan] {
        &self.spans
    }

    /// Computes average, max, and 95th-percentile frame times in milliseconds (`PROF-004`).
    #[must_use]
    pub fn summary(&self) -> FrameTelemetrySummary {
        if self.frame_durations_ns.is_empty() {
            return FrameTelemetrySummary::default();
        }
        let count = self.frame_durations_ns.len();
        let sum_ns: u128 = self.frame_durations_ns.iter().map(|&n| u128::from(n)).sum();
        let avg_ns = (sum_ns / (count as u128)) as f64;

        let mut sorted = self.frame_durations_ns.clone();
        sorted.sort_unstable();
        let max_ns = sorted[count - 1] as f64;
        let p95_idx = ((count * 95) / 100).min(count - 1);
        let p95_ns = sorted[p95_idx] as f64;

        FrameTelemetrySummary {
            frame_count: count as u64,
            avg_frame_ms: (avg_ns / 1_000_000.0) as f32,
            max_frame_ms: (max_ns / 1_000_000.0) as f32,
            p95_frame_ms: (p95_ns / 1_000_000.0) as f32,
        }
    }

    /// Exports the current frame's spans as Chrome Trace / Perfetto JSON (`chrome://tracing`).
    #[must_use]
    pub fn export_chrome_trace_json(&self) -> String {
        let mut out = String::from("{\"traceEvents\":[\n");
        for (idx, span) in self.spans.iter().enumerate() {
            let comma = if idx + 1 < self.spans.len() { "," } else { "" };
            let start_us = span.start_ns as f64 / 1_000.0;
            let dur_us = span.duration_ns as f64 / 1_000.0;
            let _ = writeln!(
                out,
                "  {{\"name\":\"{}\",\"cat\":\"{:?}\",\"ph\":\"X\",\"pid\":1,\"tid\":{},\"ts\":{start_us:.3},\"dur\":{dur_us:.3}}}{comma}",
                span.name, span.subsystem, span.thread_index
            );
        }
        out.push_str("]}\n");
        out
    }
}
