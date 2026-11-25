#![forbid(unsafe_code)]
//! 2D Counterpart to `models_mesh_generation_3d` (inspired by `raylib/examples/shapes`:
//! `shapes_basic_shapes`, `shapes_ring_drawing`, and `shapes_splines_drawing`).
//!
//! Showcases GPU signed-distance circles, rings, rounded rectangles, rotating regular polygons,
//! and interactive mouse-draggable Cubic Bezier & Catmull-Rom splines.
//!
//! Run with: `cargo run --release -p monorok-examples --example shapes_and_splines_2d`

use monorok::prelude::*;

#[derive(Debug)]
struct ShapesAndSplines2D {
    time_sec: f32,
    spline_pts: [Vec2; 5],
    dragged_idx: Option<usize>,
}

impl Game for ShapesAndSplines2D {
    fn setup(_ctx: &mut EngineContext) -> Self {
        Self {
            time_sec: 0.0,
            spline_pts: [
                Vec2::new(560.0, 220.0),
                Vec2::new(720.0, 120.0),
                Vec2::new(880.0, 340.0),
                Vec2::new(1040.0, 150.0),
                Vec2::new(1180.0, 290.0),
            ],
            dragged_idx: None,
        }
    }

    fn update(&mut self, ctx: &mut EngineContext, dt: f32) {
        if ctx.is_key_down(KeyCode::Escape) {
            ctx.request_quit();
            return;
        }
        self.time_sec += dt;

        let mouse = ctx.mouse_pos();
        if ctx.is_mouse_down(MouseButton::Left) {
            if let Some(idx) = self.dragged_idx {
                self.spline_pts[idx] = mouse;
            } else {
                for (i, &pt) in self.spline_pts.iter().enumerate() {
                    if Circle::new(pt, 18.0).contains(mouse) {
                        self.dragged_idx = Some(i);
                        break;
                    }
                }
            }
        } else {
            self.dragged_idx = None;
        }

        ctx.canvas_2d.clear(Color::rgba8(22, 27, 36, 255));
        ctx.canvas_2d.text(
            "2D GPU SDF SHAPES, RINGS & INTERACTIVE SPLINES (DRAG GOLD HANDLES WITH LMB)",
            Vec2::new(26.0, 22.0),
            17.0,
            Color::RAYWHITE,
        );

        // Left column: analytical SDF circles, rings, rounded boxes, and regular polygons.
        let pulse = 0.5 + 0.5 * (self.time_sec * 2.2).sin();
        ctx.canvas_2d
            .circle(Vec2::new(140.0, 175.0), 54.0, Color::SKYBLUE);
        ctx.canvas_2d
            .circle_stroke(Vec2::new(140.0, 175.0), 66.0, 3.0, Color::WHITE);
        ctx.canvas_2d.ring(
            Vec2::new(335.0, 175.0),
            24.0 + pulse * 14.0,
            64.0,
            Color::PINK,
        );

        ctx.canvas_2d.rounded_rect(
            Rect::new(72.0, 295.0, 165.0, 105.0),
            18.0 * pulse + 6.0,
            Color::LIME.with_alpha(0.85),
        );
        ctx.canvas_2d.rounded_rect_stroke(
            Rect::new(268.0, 295.0, 165.0, 105.0),
            22.0,
            4.0,
            Color::GOLD,
        );

        for (k, sides) in [3usize, 5, 6, 8].into_iter().enumerate() {
            let cx = 110.0 + (k as f32) * 108.0;
            ctx.canvas_2d.polygon_stroke(
                Vec2::new(cx, 540.0),
                sides,
                42.0,
                self.time_sec * (0.7 + k as f32 * 0.2),
                3.0,
                Color::from_hsv((k as f32) * 75.0, 0.78, 1.0),
            );
        }

        // Right panel: interactive Catmull-Rom spline (top) + animated Cubic Bezier (bottom).
        ctx.canvas_2d
            .polyline(&self.spline_pts, 1.5, Color::WHITE.with_alpha(0.22));
        ctx.canvas_2d
            .catmull_rom(&self.spline_pts, 20, 4.5, Color::CYAN);
        for (i, &pt) in self.spline_pts.iter().enumerate() {
            let active = self.dragged_idx == Some(i) || Circle::new(pt, 18.0).contains(mouse);
            ctx.canvas_2d
                .circle(pt, if active { 12.0 } else { 9.0 }, Color::GOLD);
            ctx.canvas_2d.circle_stroke(pt, 13.0, 2.0, Color::WHITE);
        }

        let sway = (self.time_sec * 1.6).sin() * 65.0;
        let b0 = Vec2::new(560.0, 560.0);
        let b1 = Vec2::new(740.0, 430.0 + sway);
        let b2 = Vec2::new(980.0, 670.0 - sway);
        let b3 = Vec2::new(1180.0, 540.0);
        ctx.canvas_2d
            .line(b0, b1, 1.5, Color::ORANGE.with_alpha(0.45));
        ctx.canvas_2d
            .line(b3, b2, 1.5, Color::ORANGE.with_alpha(0.45));
        ctx.canvas_2d
            .cubic_bezier(b0, b1, b2, b3, 36, 4.5, Color::ORANGE);
        for cp in [b0, b1, b2, b3] {
            ctx.canvas_2d.circle(cp, 6.5, Color::RAYWHITE);
        }
    }
}

fn main() {
    monorok_examples::run_example::<ShapesAndSplines2D>(
        "Monorok Example [2D] — SDF Shapes, Rings & Interactive Splines",
    );
}
