#![forbid(unsafe_code)]
//! Shared runner utility for the Monorok 2D & 3D Idiomatic Rust Examples Suite.
//!
//! Supports interactive desktop execution (`cargo run --release -p monorok-examples --example <name>`)
//! as well as bounded off-screen verification (`-- --frames 5`) and automated PNG capture (`-- --screenshot out.png`).

use monorok::platform::WindowConfig;
use monorok::prelude::*;

/// Launches `G` in a `1280×720` Vulkan 1.3 + WASAPI window, honoring optional `--frames N` for CI/headless runs.
///
/// # Panics
/// Panics if OS desktop window initialization fails.
pub fn run_example<G: Game>(title: &str) {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let max_frames = args
        .windows(2)
        .find(|w| w[0] == "--frames")
        .and_then(|w| w[1].parse::<u64>().ok());
    let headless = args.iter().any(|a| a == "--headless") || max_frames.is_some();

    let engine = Engine {
        window: WindowConfig {
            title: title.to_string(),
            width: 1280,
            height: 720,
            borderless_fullscreen: false,
            dpi_scale_percent: 100,
            hdr_scrgb: false,
        },
        fixed_dt_nanos: FixedClock::HZ_60_NANOS,
    };

    let summary = engine
        .run_windowed::<G>(!headless, max_frames)
        .expect("Monorok example ran cleanly");
    if headless {
        println!(
            "{title}: verified {} frame(s) ({} fixed ticks)",
            summary.frames_rendered, summary.fixed_ticks_run
        );
    }
}
