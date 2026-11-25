#![forbid(unsafe_code)]
//! 2D Counterpart to `audio_spatial_doppler_3d` (inspired by `raylib/examples/audio`:
//! `audio_sound_loading` and `audio_raw_stream`).
//!
//! Interactive 6-material procedural modal synthesizer pad: click any resonator pad (or press
//! `1`–`6`) to trigger physical 4-mode impact synthesis panned across stereo space!
//!
//! Run with: `cargo run --release -p monorok-examples --example audio_synth_and_panning_2d`

use monorok::prelude::*;
use monorok::AudioClipId;

#[derive(Clone, Copy, Debug)]
struct WavePulse {
    origin: Vec2,
    color: Color,
    age: f32,
}

#[derive(Debug)]
struct AudioSynthPanning2D {
    pulses: Vec<WavePulse>,
}

impl Game for AudioSynthPanning2D {
    fn setup(ctx: &mut EngineContext) -> Self {
        ctx.environment.camera_eye = Vec3::new(0.0, 0.0, 6.0);
        ctx.environment.camera_target = Vec3::ZERO;
        Self {
            pulses: vec![WavePulse {
                origin: Vec2::new(539.0, 360.0),
                color: Color::CYAN,
                age: 0.15,
            }],
        }
    }

    fn update(&mut self, ctx: &mut EngineContext, dt: f32) {
        if ctx.is_key_down(KeyCode::Escape) {
            ctx.request_quit();
            return;
        }

        let pads: [(&str, AudioClipId, Color, KeyCode); 6] = [
            (
                "1 STONE",
                AudioClipId::MODAL_STONE,
                Color::LIGHTGRAY,
                KeyCode::Digit1,
            ),
            (
                "2 METAL",
                AudioClipId::MODAL_METAL,
                Color::SKYBLUE,
                KeyCode::Digit2,
            ),
            (
                "3 GLASS",
                AudioClipId::MODAL_GLASS,
                Color::CYAN,
                KeyCode::Digit3,
            ),
            (
                "4 WOOD",
                AudioClipId::MODAL_WOOD,
                Color::ORANGE,
                KeyCode::Digit4,
            ),
            (
                "5 WATER",
                AudioClipId::MODAL_WATER,
                Color::BLUE,
                KeyCode::Digit5,
            ),
            (
                "6 SNOW",
                AudioClipId::MODAL_SNOW,
                Color::PINK,
                KeyCode::Digit6,
            ),
        ];

        let vp = ctx.viewport_size_vec2();
        let mouse = ctx.mouse_pos();

        ctx.canvas_2d.clear(Color::rgba8(15, 19, 28, 255));
        ctx.canvas_2d.text(
            "2D MODAL SYNTHESIS & BINAURAL STEREO PANPAD (CLICK OR PRESS 1-6)",
            Vec2::new(26.0, 22.0),
            17.0,
            Color::RAYWHITE,
        );

        for &(label, clip, col, key) in &pads {
            let idx = (clip.0 - AudioClipId::MODAL_STONE.0) as usize;
            let x = 52.0 + (idx as f32) * 198.0;
            let r = Rect::new(x, 250.0, 178.0, 220.0);
            let hovered = r.contains(mouse);
            let triggered =
                (hovered && ctx.mouse_just_pressed(MouseButton::Left)) || ctx.key_just_pressed(key);

            if triggered && self.pulses.len() < 24 {
                let trig_pt = if hovered { mouse } else { r.center() };
                let pan_x = ((r.center().x / vp.x.max(1.0)) * 2.0 - 1.0) * 8.0;
                let pitch = 0.85 + ((vp.y - trig_pt.y) / vp.y.max(1.0)) * 0.5;
                ctx.play_sfx_3d_pitched(clip, Vec3::new(pan_x, 0.0, 2.0), Vec3::ZERO, -2.0, pitch);
                self.pulses.push(WavePulse {
                    origin: trig_pt,
                    color: col,
                    age: 0.0,
                });
            }

            ctx.canvas_2d
                .rounded_rect(r, 16.0, col.with_alpha(if hovered { 0.88 } else { 0.55 }));
            ctx.canvas_2d
                .rounded_rect_stroke(r, 16.0, 2.5, Color::WHITE);
            ctx.canvas_2d
                .text(label, Vec2::new(r.x + 24.0, r.y + 98.0), 18.0, Color::SLATE);
        }

        for p in &mut self.pulses {
            p.age += dt;
            let radius = 16.0 + p.age * 260.0;
            let alpha = (1.0 - p.age / 1.2).clamp(0.0, 1.0);
            ctx.canvas_2d
                .circle_stroke(p.origin, radius, 3.5, p.color.with_alpha(alpha));
        }
        self.pulses.retain(|p| p.age < 1.2);
    }
}

fn main() {
    monorok_examples::run_example::<AudioSynthPanning2D>(
        "Monorok Example [2D] — Procedural Modal Synth & Stereo Panning",
    );
}
