#![forbid(unsafe_code)]
//! 2D Counterpart to `textures_and_terrain_3d` (inspired by `raylib/examples/textures`:
//! `textures_image_generation`, `textures_image_processing`, and `textures_particles_blending`).
//!
//! Generates 4 procedural textures (`checkerboard`, `voronoi_cellular`, `radial_gradient`, and
//! `box_blurred`+`inverted`) at startup and runs a 200-particle interactive fountain.
//!
//! Run with: `cargo run --release -p monorok-examples --example textures_and_particles_2d`

use monorok::prelude::*;

#[derive(Clone, Copy, Debug)]
struct Particle2D {
    pos: Vec2,
    vel: Vec2,
    hue: f32,
    life: f32,
}

#[derive(Debug)]
struct TexturesAndParticles2D {
    tex_ids: [u32; 4],
    particles: Vec<Particle2D>,
    spawn_cursor: usize,
    time_sec: f32,
}

impl Game for TexturesAndParticles2D {
    fn setup(ctx: &mut EngineContext) -> Self {
        let checker =
            ProceduralImage::checkerboard(128, 128, 8, 8, Color::SKYBLUE, Color::DARKBLUE);
        let voronoi = ProceduralImage::voronoi_cellular(128, 128, 20, 7).tinted(Color::GOLD);
        let radial =
            ProceduralImage::radial_gradient(128, 128, 1.8, Color::WHITE, Color::TRANSPARENT);
        let processed = ProceduralImage::voronoi_cellular(128, 128, 18, 99)
            .inverted()
            .box_blurred(2)
            .tinted(Color::PINK);

        let tex_ids = [
            ctx.register_image(&checker),
            ctx.register_image(&voronoi),
            ctx.register_image(&radial),
            ctx.register_image(&processed),
        ];

        Self {
            tex_ids,
            particles: vec![
                Particle2D {
                    pos: Vec2::new(-100.0, -100.0),
                    vel: Vec2::ZERO,
                    hue: 0.0,
                    life: 0.0,
                };
                180
            ],
            spawn_cursor: 0,
            time_sec: 0.0,
        }
    }

    fn update(&mut self, ctx: &mut EngineContext, dt: f32) {
        if ctx.is_key_down(KeyCode::Escape) {
            ctx.request_quit();
            return;
        }
        self.time_sec += dt;

        let emitter = if ctx.mouse_pos().length_sq() > 4.0 {
            ctx.mouse_pos()
        } else {
            Vec2::new(880.0, 420.0)
        };

        for k in 0..3 {
            let idx = self.spawn_cursor % self.particles.len();
            self.spawn_cursor = self.spawn_cursor.wrapping_add(1);
            let ang = self.time_sec * 7.0 + (k as f32) * 2.1;
            self.particles[idx] = Particle2D {
                pos: emitter,
                vel: Vec2::new(ang.cos() * 140.0, -240.0 + ang.sin() * 90.0),
                hue: (self.time_sec * 95.0 + k as f32 * 30.0) % 360.0,
                life: 1.0,
            };
        }

        ctx.canvas_2d.clear(Color::rgba8(16, 20, 28, 255));
        ctx.canvas_2d.text(
            "2D PROCEDURAL TEXTURES & PARTICLE FOUNTAIN (MOVE MOUSE TO STEER EMITTER)",
            Vec2::new(26.0, 22.0),
            17.0,
            Color::RAYWHITE,
        );

        let labels = ["CHECKER", "VORONOI", "RADIAL GLOW", "INVERT+BLUR"];
        for (i, (&tid, &lbl)) in self.tex_ids.iter().zip(&labels).enumerate() {
            let y = 86.0 + (i as f32) * 148.0;
            let r = Rect::new(42.0, y, 124.0, 124.0);
            ctx.canvas_2d.sprite(tid, r, Color::WHITE);
            ctx.canvas_2d.rect_stroke(r, 2.0, Color::LIGHTGRAY);
            ctx.canvas_2d
                .text(lbl, Vec2::new(182.0, y + 52.0), 16.0, Color::GOLD);
        }

        let glow_tex = self.tex_ids[2];
        for p in &mut self.particles {
            if p.life <= 0.0 {
                continue;
            }
            p.vel.y += 380.0 * dt;
            p.pos += p.vel * dt;
            p.life = (p.life - dt * 0.72).max(0.0);
            let size = 14.0 + (1.0 - p.life) * 28.0;
            let col = Color::from_hsv(p.hue, 0.85, 1.0).with_alpha(p.life * 0.85);
            ctx.canvas_2d.sprite(
                glow_tex,
                Rect::from_center_size(p.pos, Vec2::splat(size)),
                col,
            );
        }
    }
}

fn main() {
    monorok_examples::run_example::<TexturesAndParticles2D>(
        "Monorok Example [2D] — Procedural ImageGen & Particle Fountain",
    );
}
