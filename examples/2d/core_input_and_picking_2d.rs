#![forbid(unsafe_code)]
//! 2D Counterpart to `core_input_and_picking_3d` (inspired by `raylib/examples/core`:
//! `core_basic_window`, `core_input_keys`, `core_input_mouse`, and `shapes_easings_box_anim`).
//!
//! Run with: `cargo run --release -p monorok-examples --example core_input_and_picking_2d`

use monorok::prelude::*;

#[derive(Clone, Copy, Debug)]
struct EasedCard {
    base_rect: Rect,
    color: Color,
    curve: Ease,
    label: &'static str,
    anim_t: f32,
}

#[derive(Debug)]
struct CoreInputPicking2D {
    player_pos: Vec2,
    cards: [EasedCard; 4],
    selected_idx: Option<usize>,
    prev_lmb: bool,
    trail: [Vec2; 16],
    trail_head: usize,
}

impl Game for CoreInputPicking2D {
    fn setup(_ctx: &mut EngineContext) -> Self {
        let start = Vec2::new(640.0, 480.0);
        Self {
            player_pos: start,
            cards: [
                EasedCard {
                    base_rect: Rect::new(110.0, 170.0, 220.0, 130.0),
                    color: Color::SKYBLUE,
                    curve: Ease::BackOut,
                    label: "BACK OUT",
                    anim_t: 1.0,
                },
                EasedCard {
                    base_rect: Rect::new(390.0, 170.0, 220.0, 130.0),
                    color: Color::GOLD,
                    curve: Ease::ElasticOut,
                    label: "ELASTIC OUT",
                    anim_t: 1.0,
                },
                EasedCard {
                    base_rect: Rect::new(670.0, 170.0, 220.0, 130.0),
                    color: Color::LIME,
                    curve: Ease::BounceOut,
                    label: "BOUNCE OUT",
                    anim_t: 1.0,
                },
                EasedCard {
                    base_rect: Rect::new(950.0, 170.0, 220.0, 130.0),
                    color: Color::PINK,
                    curve: Ease::CubicInOut,
                    label: "CUBIC IN/OUT",
                    anim_t: 1.0,
                },
            ],
            selected_idx: Some(1),
            prev_lmb: false,
            trail: [start; 16],
            trail_head: 0,
        }
    }

    fn update(&mut self, ctx: &mut EngineContext, dt: f32) {
        if ctx.is_key_down(KeyCode::Escape) {
            ctx.request_quit();
            return;
        }

        let vp = ctx.viewport_size_vec2();
        let mut dir = Vec2::ZERO;
        if ctx.is_key_down(KeyCode::KeyW) || ctx.is_key_down(KeyCode::ArrowUp) {
            dir.y -= 1.0;
        }
        if ctx.is_key_down(KeyCode::KeyS) || ctx.is_key_down(KeyCode::ArrowDown) {
            dir.y += 1.0;
        }
        if ctx.is_key_down(KeyCode::KeyA) || ctx.is_key_down(KeyCode::ArrowLeft) {
            dir.x -= 1.0;
        }
        if ctx.is_key_down(KeyCode::KeyD) || ctx.is_key_down(KeyCode::ArrowRight) {
            dir.x += 1.0;
        }
        if dir.length_sq() > 0.0 {
            self.player_pos += dir.normalize_or_zero() * (340.0 * dt);
            self.player_pos = Vec2::new(
                self.player_pos.x.clamp(32.0, vp.x - 32.0),
                self.player_pos.y.clamp(80.0, vp.y - 32.0),
            );
        }

        self.trail_head = (self.trail_head + 1) % self.trail.len();
        self.trail[self.trail_head] = self.player_pos;

        let mouse = ctx.mouse_pos();
        let lmb = ctx.is_mouse_down(MouseButton::Left);
        if lmb && !self.prev_lmb {
            for (idx, card) in self.cards.iter_mut().enumerate() {
                if card.base_rect.contains(mouse) {
                    self.selected_idx = Some(idx);
                    card.anim_t = 0.0;
                }
            }
        }
        self.prev_lmb = lmb;

        ctx.canvas_2d.clear(Color::SLATE);
        ctx.canvas_2d.text(
            "2D CORE INPUT, EASING & MOUSE PICKING (WASD MOVE | LMB CLICK CARDS)",
            Vec2::new(28.0, 24.0),
            18.0,
            Color::RAYWHITE,
        );

        for (idx, card) in self.cards.iter_mut().enumerate() {
            card.anim_t = (card.anim_t + dt * 1.4).min(1.0);
            let hovered = card.base_rect.contains(mouse);
            let selected = self.selected_idx == Some(idx);
            let pop = card.curve.tween(-18.0, 0.0, card.anim_t);
            let pad = if selected {
                8.0
            } else if hovered {
                4.0
            } else {
                0.0
            };
            let r = Rect::new(
                card.base_rect.x - pad,
                card.base_rect.y + pop - pad,
                card.base_rect.width + pad * 2.0,
                card.base_rect.height + pad * 2.0,
            );
            ctx.canvas_2d.rounded_rect(
                r,
                14.0,
                card.color.with_alpha(if selected { 0.95 } else { 0.72 }),
            );
            if selected || hovered {
                ctx.canvas_2d
                    .rounded_rect_stroke(r, 14.0, 3.0, Color::WHITE);
            }
            ctx.canvas_2d.text(
                card.label,
                Vec2::new(r.x + 18.0, r.y + 52.0),
                17.0,
                Color::SLATE,
            );
        }

        for k in 0..self.trail.len() {
            let slot = (self.trail_head + k + 1) % self.trail.len();
            let frac = (k as f32 + 1.0) / (self.trail.len() as f32);
            ctx.canvas_2d.circle(
                self.trail[slot],
                6.0 + frac * 16.0,
                Color::CYAN.with_alpha(frac * 0.45),
            );
        }
        ctx.canvas_2d.circle(self.player_pos, 22.0, Color::CYAN);
        ctx.canvas_2d
            .circle_stroke(self.player_pos, 26.0, 2.5, Color::WHITE);
        ctx.canvas_2d
            .line(self.player_pos, mouse, 2.0, Color::GOLD.with_alpha(0.65));
        ctx.canvas_2d.ring(mouse, 6.0, 10.0, Color::GOLD);
    }
}

fn main() {
    monorok_examples::run_example::<CoreInputPicking2D>(
        "Monorok Example [2D] — Core Input, Easing & Picking",
    );
}
