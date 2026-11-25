#![forbid(unsafe_code)]
//! 2D Counterpart to `collision_physics_3d` (inspired by `raylib/examples/shapes/shapes_collision_area`).
//!
//! Demonstrates idiomatic `Rect::intersection`, `Circle::overlaps_rect`, and `segment_intersection_2d`
//! raycasts with exact overlap area highlighting.
//!
//! Run with: `cargo run --release -p monorok-examples --example collision_arena_2d`

use monorok::prelude::*;

#[derive(Debug)]
struct CollisionArena2D {
    time_sec: f32,
    drifter: Rect,
    drifter_vx: f32,
    static_pillar: Rect,
}

impl Game for CollisionArena2D {
    fn setup(_ctx: &mut EngineContext) -> Self {
        Self {
            time_sec: 0.0,
            drifter: Rect::new(380.0, 230.0, 230.0, 140.0),
            drifter_vx: 190.0,
            static_pillar: Rect::new(760.0, 400.0, 210.0, 160.0),
        }
    }

    fn update(&mut self, ctx: &mut EngineContext, dt: f32) {
        if ctx.is_key_down(KeyCode::Escape) {
            ctx.request_quit();
            return;
        }
        self.time_sec += dt;

        self.drifter.x += self.drifter_vx * dt;
        if self.drifter.x < 120.0 || self.drifter.x + self.drifter.width > 1140.0 {
            self.drifter_vx = -self.drifter_vx;
        }

        let raw_mouse = ctx.mouse_pos();
        let mouse = if raw_mouse.length_sq() > 1.0 {
            raw_mouse
        } else {
            Vec2::new(
                540.0 + (self.time_sec * 1.3).cos() * 210.0,
                340.0 + (self.time_sec * 1.9).sin() * 110.0,
            )
        };
        let probe_box = Rect::from_center_size(mouse, Vec2::new(150.0, 110.0));
        let orbit_circle = Circle::new(
            mouse
                + Vec2::new(
                    (self.time_sec * 2.4).cos() * 125.0,
                    (self.time_sec * 2.4).sin() * 125.0,
                ),
            34.0,
        );

        let overlap_a = probe_box.intersection(self.drifter);
        let overlap_b = probe_box.intersection(self.static_pillar);
        let circle_hit = orbit_circle.overlaps_rect(self.drifter)
            || orbit_circle.overlaps_rect(self.static_pillar);

        ctx.canvas_2d.clear(Color::rgba8(20, 25, 34, 255));

        ctx.canvas_2d
            .rounded_rect(self.drifter, 8.0, Color::SKYBLUE.with_alpha(0.65));
        ctx.canvas_2d
            .rounded_rect(self.static_pillar, 8.0, Color::PURPLE.with_alpha(0.65));
        ctx.canvas_2d
            .rounded_rect(probe_box, 8.0, Color::GOLD.with_alpha(0.55));
        ctx.canvas_2d.rect_stroke(probe_box, 2.0, Color::GOLD);

        let mut total_area = 0.0_f32;
        for ov in [overlap_a, overlap_b].into_iter().flatten() {
            total_area += ov.width * ov.height;
            ctx.canvas_2d.rect(ov, Color::RED.with_alpha(0.88));
            ctx.canvas_2d.rect_stroke(ov, 2.5, Color::WHITE);
        }

        ctx.canvas_2d.circle(
            orbit_circle.center,
            orbit_circle.radius,
            if circle_hit { Color::RED } else { Color::LIME },
        );

        // Sweeping 2D laser segment vs box edges!
        let ray_start = Vec2::new(110.0, 610.0);
        let ray_end = mouse;
        ctx.canvas_2d
            .line(ray_start, ray_end, 2.5, Color::CYAN.with_alpha(0.85));
        for target in [self.drifter, self.static_pillar] {
            let tl = target.min();
            let br = target.max();
            let tr = Vec2::new(br.x, tl.y);
            let bl = Vec2::new(tl.x, br.y);
            for (e0, e1) in [(tl, tr), (tr, br), (br, bl), (bl, tl)] {
                if let Some(hit_pt) = segment_intersection_2d(ray_start, ray_end, e0, e1) {
                    ctx.canvas_2d.ring(hit_pt, 5.0, 11.0, Color::MAGENTA);
                }
            }
        }

        ctx.canvas_2d.text(
            format!(
                "2D COLLISION ARENA | OVERLAP AREA: {total_area:.0} PX^2 | CIRCLE HIT: {circle_hit}"
            ),
            Vec2::new(26.0, 22.0),
            18.0,
            if total_area > 0.0 {
                Color::RED
            } else {
                Color::RAYWHITE
            },
        );
    }
}

fn main() {
    monorok_examples::run_example::<CollisionArena2D>(
        "Monorok Example [2D] — Rect Overlap, Circle & Segment Collisions",
    );
}
