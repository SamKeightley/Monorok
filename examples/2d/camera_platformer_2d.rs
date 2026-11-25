#![forbid(unsafe_code)]
//! 2D Counterpart to `camera_modes_3d` (inspired by `raylib/examples/core/core_2d_camera_platformer`).
//!
//! Demonstrates closure-scoped `ctx.canvas_2d.with_camera(&self.camera, |world| ...)` with smooth
//! exponential follow, mouse-wheel zoom, gravity, jumping, and platform collision.
//!
//! Run with: `cargo run --release -p monorok-examples --example camera_platformer_2d`

use monorok::prelude::*;

#[derive(Debug)]
struct CameraPlatformer2D {
    player_pos: Vec2,
    player_vel: Vec2,
    grounded: bool,
    camera: Camera2D,
    platforms: Vec<(Rect, Color)>,
    buildings: Vec<(Rect, Color)>,
}

impl Game for CameraPlatformer2D {
    fn setup(_ctx: &mut EngineContext) -> Self {
        let mut buildings = Vec::with_capacity(28);
        for i in 0..28 {
            let h = 140.0 + ((i * 73) % 260) as f32;
            let w = 68.0 + ((i * 31) % 52) as f32;
            let x = -900.0 + (i as f32) * 82.0;
            let shade = 0.20 + ((i % 5) as f32) * 0.05;
            buildings.push((
                Rect::new(x, 320.0 - h, w, h),
                Color::rgb(shade, shade * 1.15, shade * 1.45),
            ));
        }

        let platforms = vec![
            (Rect::new(-1000.0, 320.0, 2400.0, 90.0), Color::DARKGRAY),
            (Rect::new(-280.0, 220.0, 180.0, 22.0), Color::SKYBLUE),
            (Rect::new(-30.0, 145.0, 200.0, 22.0), Color::GOLD),
            (Rect::new(240.0, 210.0, 190.0, 22.0), Color::LIME),
            (Rect::new(500.0, 125.0, 210.0, 22.0), Color::ORANGE),
        ];

        Self {
            player_pos: Vec2::new(40.0, 280.0),
            player_vel: Vec2::ZERO,
            grounded: false,
            camera: Camera2D::new(Vec2::new(40.0, 220.0), Vec2::new(640.0, 400.0), 1.0),
            platforms,
            buildings,
        }
    }

    fn fixed_update(&mut self, ctx: &mut EngineContext, dt: f32) {
        let mut move_x = 0.0_f32;
        if ctx.is_key_down(KeyCode::KeyA) || ctx.is_key_down(KeyCode::ArrowLeft) {
            move_x -= 1.0;
        }
        if ctx.is_key_down(KeyCode::KeyD) || ctx.is_key_down(KeyCode::ArrowRight) {
            move_x += 1.0;
        }
        self.player_vel.x = move_x * 310.0;

        if self.grounded
            && (ctx.is_key_down(KeyCode::Space)
                || ctx.is_key_down(KeyCode::KeyW)
                || ctx.is_key_down(KeyCode::ArrowUp))
        {
            self.player_vel.y = -520.0;
            self.grounded = false;
        }

        self.player_vel.y += 1150.0 * dt;
        let prev_bottom = self.player_pos.y + 20.0;
        self.player_pos += self.player_vel * dt;

        self.grounded = false;
        let player_box = Rect::from_center_size(self.player_pos, Vec2::new(32.0, 40.0));
        for &(plat, _) in &self.platforms {
            if self.player_vel.y >= 0.0 && prev_bottom <= plat.y + 8.0 && player_box.overlaps(plat)
            {
                self.player_pos.y = plat.y - 20.0;
                self.player_vel.y = 0.0;
                self.grounded = true;
                break;
            }
        }
    }

    fn update(&mut self, ctx: &mut EngineContext, dt: f32) {
        if ctx.is_key_down(KeyCode::Escape) {
            ctx.request_quit();
            return;
        }
        if ctx.is_key_down(KeyCode::KeyR) {
            self.player_pos = Vec2::new(40.0, 100.0);
            self.player_vel = Vec2::ZERO;
            self.camera.zoom = 1.0;
        }

        let vp = ctx.viewport_size_vec2();
        self.camera.offset = Vec2::new(vp.x * 0.5, vp.y * 0.58);
        let wheel = ctx.scroll_delta();
        if wheel.abs() > 0.01 {
            self.camera.zoom = (self.camera.zoom + wheel * 0.12).clamp(0.45, 2.6);
        }
        self.camera
            .smooth_follow(self.player_pos - Vec2::new(0.0, 45.0), 6.5, dt);

        ctx.canvas_2d.clear(Color::rgba8(18, 24, 38, 255));
        let buildings = &self.buildings;
        let platforms = &self.platforms;
        let p_pos = self.player_pos;

        ctx.canvas_2d.with_camera(&self.camera, |world| {
            world.grid(24, 80.0, Color::WHITE.with_alpha(0.06));
            for &(b_rect, b_col) in buildings {
                world.rect(b_rect, b_col);
            }
            for &(p_rect, p_col) in platforms {
                world.rounded_rect(p_rect, 5.0, p_col);
            }
            let hero = Rect::from_center_size(p_pos, Vec2::new(32.0, 40.0));
            world.rounded_rect(hero, 7.0, Color::CYAN);
            world.rect_stroke(hero, 2.0, Color::WHITE);
        });

        ctx.canvas_2d.text(
            format!(
                "2D CAMERA PLATFORMER | A/D MOVE | SPACE JUMP | WHEEL ZOOM ({:.2}X) | R RESET",
                self.camera.zoom
            ),
            Vec2::new(24.0, 22.0),
            17.0,
            Color::RAYWHITE,
        );
    }
}

fn main() {
    monorok_examples::run_example::<CameraPlatformer2D>(
        "Monorok Example [2D] — Smooth Camera2D Platformer",
    );
}
