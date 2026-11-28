//! Zero-overhead CPU/GPU profiling zones, per-subsystem memory budget telemetry (`MEM-004`),
//! frame-time statistics, and Chrome/Perfetto + Tracy timeline exporters (`PROF-001`..`PROF-004`).

use std::collections::BTreeMap;
use std::fmt::Write as _;

use crate::{FrameArena, SubsystemTag};

/// Live and peak byte usage recorded for a single [`SubsystemTag`] (`MEM-004`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SubsystemMemoryStats {
    pub current_bytes: u64,
    pub high_water_bytes: u64,
}

/// Per-subsystem current & high-water memory budget monitor (`MEM-004`, `TOOL-005`).
#[derive(Clone, Debug, Default)]
pub struct MemoryBudgetTracker {
    subsystems: BTreeMap<SubsystemTag, SubsystemMemoryStats>,
}

impl MemoryBudgetTracker {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            subsystems: BTreeMap::new(),
        }
    }

    pub fn record_alloc(&mut self, tag: SubsystemTag, bytes: u64) {
        let entry = self.subsystems.entry(tag).or_default();
        entry.current_bytes = entry.current_bytes.saturating_add(bytes);
        entry.high_water_bytes = entry.high_water_bytes.max(entry.current_bytes);
    }

    pub fn record_free(&mut self, tag: SubsystemTag, bytes: u64) {
        let entry = self.subsystems.entry(tag).or_default();
        entry.current_bytes = entry.current_bytes.saturating_sub(bytes);
    }

    pub fn observe_arena(&mut self, arena: &FrameArena) {
        let entry = self.subsystems.entry(arena.tag()).or_default();
        entry.current_bytes = arena.used_bytes() as u64;
        entry.high_water_bytes = entry.high_water_bytes.max(arena.high_water_bytes() as u64);
    }

    #[must_use]
    pub fn stats(&self, tag: SubsystemTag) -> SubsystemMemoryStats {
        self.subsystems.get(&tag).copied().unwrap_or_default()
    }

    #[must_use]
    pub fn total_current_bytes(&self) -> u64 {
        self.subsystems.values().map(|s| s.current_bytes).sum()
    }

    #[must_use]
    pub fn total_high_water_bytes(&self) -> u64 {
        self.subsystems.values().map(|s| s.high_water_bytes).sum()
    }

    #[must_use]
    pub fn snapshot(&self) -> Vec<(SubsystemTag, SubsystemMemoryStats)> {
        self.subsystems.iter().map(|(&k, &v)| (k, v)).collect()
    }
}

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

/// Hardware GPU pass-level frame telemetry (`PROF-002`, `PROF-004`, `TOOL-005`).
///
/// Captures zero-stall ring-buffered `VkQueryPool` pass timings (in milliseconds) alongside
/// CPU/GPU culling and LOD selection counters for the live `F12` Studio Inspector HUD.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct GpuFrameTimings {
    /// End-to-end GPU command-buffer execution time (`ms`).
    pub total_gpu_ms: f32,
    /// Primary pass (`TLAS` + Caustic Photons + `ReSTIR GI` on `HighEnd`, or `Vis64` raster on `Modern`, `ms`).
    pub primary_or_vis_ms: f32,
    /// Denoiser / depth-pyramid pass (Histogram + `SVGF` À-Trous on `HighEnd`, or `Hi-Z` build on `Modern`, `ms`).
    pub denoise_or_hiz_ms: f32,
    /// Temporal resolve, cinematic post-processing, and PBR shade pass (`ms`).
    pub post_or_shade_ms: f32,
    /// Tiled `16x16` 2D Sprite / `UI` / `MSDF` composite & swapchain blit (`ms`).
    pub ui_composite_ms: f32,
    /// Frustum- or `Hi-Z`-culled instances/triangles recorded on the latest frame.
    pub culled_primitives: u32,
    /// Automatic distance `MeshLodStep` switches recorded on the latest frame.
    pub lod_switches: u32,
    /// `true` when running the `Modern` (`Vis64` + `Hi-Z`) compute rasterizer rather than `HighEnd` RT.
    pub modern_tier_active: bool,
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

    /// Records a hardware GPU timestamp pass span (`PROF-002`).
    pub fn record_gpu_pass(&mut self, pass_name: &'static str, start_ns: u64, duration_ns: u64) {
        self.record_span(pass_name, SubsystemTag::Render, 99, start_ns, duration_ns);
    }

    /// Appends hardware pass breakdown spans from [`GpuFrameTimings`] onto the GPU timeline track (`PROF-002`).
    pub fn ingest_gpu_timings(&mut self, timings: &GpuFrameTimings) {
        if !self.enabled || timings.total_gpu_ms <= 0.0 {
            return;
        }
        let to_ns = |ms: f32| (f64::from(ms.max(0.0)) * 1_000_000.0) as u64;
        let d0 = to_ns(timings.primary_or_vis_ms);
        let d1 = to_ns(timings.denoise_or_hiz_ms);
        let d2 = to_ns(timings.post_or_shade_ms);
        let d3 = to_ns(timings.ui_composite_ms);
        let (p0, p1, p2) = if timings.modern_tier_active {
            ("GPU::Vis64Raster", "GPU::HiZMipBuild", "GPU::ShadePbrPost")
        } else {
            (
                "GPU::RtPrimaryGi",
                "GPU::HistogramSvgf",
                "GPU::TemporalPost",
            )
        };
        self.record_gpu_pass(p0, 0, d0);
        self.record_gpu_pass(p1, d0, d1);
        self.record_gpu_pass(p2, d0 + d1, d2);
        self.record_gpu_pass("GPU::UiComposite", d0 + d1 + d2, d3);
    }

    /// Exports CPU and GPU spans in Tracy-compatible CSV zone format (`PROF-003`).
    #[must_use]
    pub fn export_tracy_csv(&self) -> String {
        let mut out = String::from("zone_name,subsystem,thread_id,start_ns,duration_ns\n");
        for span in &self.spans {
            let _ = writeln!(
                out,
                "{},{:?},{},{},{}",
                span.name, span.subsystem, span.thread_index, span.start_ns, span.duration_ns
            );
        }
        out
    }
}
