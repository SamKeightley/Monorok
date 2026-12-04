#![forbid(unsafe_code)]
//! Example 15 (`UI-002 · TOOL-009`): Monorok Immediate-Mode GUI & Game Creator Editor.
//!
//! Run interactively on desktop:
//!   `cargo run --release -p monorok-examples --example monorok_ui_game_editor`
//! Or verify deterministically in headless CI:
//!   `cargo run --release -p monorok-examples --example monorok_ui_game_editor -- --headless`

use monorok::{CreatorEditor, Engine};

fn main() {
    if std::env::args().any(|a| a == "--headless") {
        let summary = Engine::default().run_headless::<CreatorEditor>(12);
        println!(
            "monorok_ui_game_editor headless verified: {} ticks, {} instances (0x{:016X})",
            summary.fixed_ticks_run, summary.extracted_instances, summary.world_state_hash
        );
    } else {
        let mut engine = Engine::default().with_title(
            "Monorok Creator Studio — Immediate UI (F5 Play · Tab Sculpt · Ctrl+P Parent · Shift+A Add · F3 Search)",
        );
        engine.window.width = 1680;
        engine.window.height = 1000;
        let _ = engine.run_windowed::<CreatorEditor>(true, None);
    }
}
