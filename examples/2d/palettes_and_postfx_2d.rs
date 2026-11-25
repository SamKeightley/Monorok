#![forbid(unsafe_code)]
//! 2D Counterpart to `shaders_pbr_and_optics_3d` (inspired by `raylib/examples/shapes/shapes_colors_palette`
//! and `shaders/shaders_palette_switch`).
//!
//! Interactive sRGB/HSV color palette inspector + animated polar harmonic rosette.
//!
//! Run with: `cargo run --release -p monorok-examples --example palettes_and_postfx_2d`

use std::f32::consts::TAU;

use monorok::prelude::*;

#[derive(Debug)]
struct PalettesAndPostfx2D {
    time_sec: f32,
}

impl Game for PalettesAndPostfx2D {
    fn setup(_ctx: &mut EngineContext) -> Self {
        Self { time_sec: 0.0 }
    }

    fn update(&mut self, ctx: &mut EngineContext, dt: f32) {
        if ctx.is_key_down(KeyCode::Escape) {
            ctx.request_quit();
            return;
        }
        self.time_sec += dt;

        let swatches: [(&str, Color); 16] = [
            ("GOLD", Color::GOLD),
            ("ORANGE", Color::ORANGE),
            ("RED", Color::RED),
            ("MAROON", Color::MAROON),
            ("PINK", Color::PINK),
            ("MAGENTA", Color::MAGENTA),
            ("PURPLE", Color::PURPLE),
            ("VIOLET", Color::VIOLET),
            ("SKYBLUE", Color::SKYBLUE),
            ("CYAN", Color::CYAN),
            ("BLUE", Color::BLUE),
            ("DARKBLUE", Color::DARKBLUE),
            ("GREEN", Color::GREEN),
            ("LIME", Color::LIME),
            ("BEIGE", Color::BEIGE),
            ("RAYWHITE", Color::RAYWHITE),
        ];

        let mouse = ctx.mouse_pos();
        ctx.canvas_2d.clear(Color::rgba8(18, 21, 29, 255));
        ctx.canvas_2d.text(
            "2D COLOR PALETTE & HSV HARMONIC ROSETTE (HOVER SWATCHES TO INSPECT)",
            Vec2::new(26.0, 22.0),
            17.0,
            Color::RAYWHITE,
        );

        for (idx, &(name, col)) in swatches.iter().enumerate() {
            let col_idx = idx % 4;
            let row_idx = idx / 4;
            let base = Rect::new(
                36.0 + (col_idx as f32) * 146.0,
                84.0 + (row_idx as f32) * 142.0,
                132.0,
                124.0,
            );
            let hovered = base.contains(mouse);
            let draw_r = if hovered { base.inflated(6.0) } else { base };
            ctx.canvas_2d.rounded_rect(draw_r, 12.0, col);
            if hovered {
                ctx.canvas_2d
                    .rounded_rect_stroke(draw_r, 12.0, 3.0, Color::WHITE);
                let [r8, g8, b8, _] = col.to_rgba8();
                ctx.canvas_2d.text(
                    format!("{name} RGB({r8},{g8},{b8})"),
                    Vec2::new(36.0, 668.0),
                    17.0,
                    col,
                );
            } else {
                ctx.canvas_2d.text(
                    name,
                    Vec2::new(draw_r.x + 10.0, draw_r.y + 96.0),
                    13.0,
                    Color::SLATE,
                );
            }
        }

        // Animated 24-petal HSV harmonic rosette on the right half!
        let center = Vec2::new(955.0, 375.0);
        for i in 0..24 {
            let frac = (i as f32) / 24.0;
            let ang = frac * TAU + self.time_sec * 0.55;
            let rad = 125.0 + 48.0 * (self.time_sec * 1.8 + frac * TAU * 3.0).sin();
            let pos = center + Vec2::new(ang.cos() * rad, ang.sin() * rad);
            let c = Color::from_hsv((frac * 360.0 + self.time_sec * 40.0) % 360.0, 0.82, 1.0);
            ctx.canvas_2d.line(center, pos, 2.5, c.with_alpha(0.45));
            ctx.canvas_2d.ring(pos, 14.0, 26.0, c.with_alpha(0.88));
        }
    }
}

fn main() {
    monorok_examples::run_example::<PalettesAndPostfx2D>(
        "Monorok Example [2D] — Color Palette & HSV Rosette",
    );
}
