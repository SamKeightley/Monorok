#![forbid(unsafe_code)]
//! Shared runner utility for the Monorok 2D & 3D Idiomatic Rust Examples Suite.
//!
//! Supports interactive desktop execution (`cargo run --release -p monorok-examples --example <name>`)
//! as well as bounded off-screen verification (`-- --frames 5`) and automated PNG capture (`-- --screenshot out.png`).

use monorok::platform::WindowConfig;
use monorok::prelude::*;

struct ScreenshotHarness<G: Game> {
    inner: G,
    frame_idx: u64,
    capture_frame: u64,
    screenshot_path: Option<String>,
}

impl<G: Game> Game for ScreenshotHarness<G> {
    fn setup(ctx: &mut EngineContext) -> Self {
        let args: Vec<String> = std::env::args().skip(1).collect();
        let max_frames = args
            .windows(2)
            .find(|w| w[0] == "--frames")
            .and_then(|w| w[1].parse::<u64>().ok());
        let screenshot_path = args
            .windows(2)
            .find(|w| w[0] == "--screenshot")
            .map(|w| w[1].clone());
        let capture_frame = max_frames.unwrap_or(24).saturating_sub(1);
        Self {
            inner: G::setup(ctx),
            frame_idx: 0,
            capture_frame,
            screenshot_path,
        }
    }

    fn fixed_update(&mut self, ctx: &mut EngineContext, fixed_dt: f32) {
        self.inner.fixed_update(ctx, fixed_dt);
    }

    fn update(&mut self, ctx: &mut EngineContext, dt: f32) {
        self.inner.update(ctx, dt);
    }

    fn late_update(&mut self, ctx: &mut EngineContext, dt: f32) {
        self.inner.late_update(ctx, dt);
        if self.frame_idx == self.capture_frame {
            if let Some(path) = self.screenshot_path.take() {
                ctx.request_screenshot(path);
            }
        }
        self.frame_idx += 1;
    }
}

/// Launches `G` in a `1280×720` Vulkan 1.3 + WASAPI window, honoring optional `--frames N` and `--screenshot <path>`.
///
/// # Panics
/// Panics if OS desktop window initialization fails.
pub fn run_example<G: Game>(title: &str) {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let explicit_frames = args
        .windows(2)
        .find(|w| w[0] == "--frames")
        .and_then(|w| w[1].parse::<u64>().ok());
    let has_screenshot = args.windows(2).any(|w| w[0] == "--screenshot");
    let max_frames = explicit_frames.or_else(|| has_screenshot.then_some(24));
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

    let summary = if has_screenshot {
        engine
            .run_windowed::<ScreenshotHarness<G>>(!headless, max_frames)
            .expect("Monorok example screenshot capture ran cleanly")
    } else {
        engine
            .run_windowed::<G>(!headless, max_frames)
            .expect("Monorok example ran cleanly")
    };
    if headless {
        println!(
            "{title}: verified {} frame(s) ({} fixed ticks)",
            summary.frames_rendered, summary.fixed_ticks_run
        );
    }
}
