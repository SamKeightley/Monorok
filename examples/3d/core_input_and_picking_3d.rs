#![forbid(unsafe_code)]
//! 3D Counterpart to `core_input_and_picking_2d` (inspired by `raylib/examples/core/core_3d_picking`).
//!
//! Demonstrates `ctx.screen_ray(mouse)` 3D ray-sphere picking, `WASD` 3D entity movement,
//! `Ease::BounceOut` selection animation, and `ctx.world_to_screen(pos)` 2D HUD overlays!
//!
//! Run with: `cargo run --release -p monorok-examples --example core_input_and_picking_3d`

use monorok::prelude::*;

#[derive(Clone, Copy, Debug)]
struct PickableNode {
    entity: Entity,
    base_pos: Vec3,
    radius: f32,
    name: &'static str,
    color: Color,
    bounce_t: f32,
}

#[derive(Debug)]
struct CoreInputPicking3D {
    hero: Entity,
    hero_pos: Vec3,
    nodes: Vec<PickableNode>,
    selected: Option<usize>,
    prev_lmb: bool,
}

impl Game for CoreInputPicking3D {
    fn setup(ctx: &mut EngineContext) -> Self {
        ctx.environment.camera_eye = Vec3::new(0.0, 5.2, 8.8);
        ctx.environment.camera_target = Vec3::new(0.0, 0.8, 0.0);

        let floor_mesh = ctx
            .assets
            .register_mesh(RuntimeMeshAsset::plane(16.0, 16.0, 2, 2));
        let sphere_mesh = ctx
            .assets
            .register_mesh(RuntimeMeshAsset::uv_sphere(0.65, 20, 32));
        let _floor = ctx.spawn_pbr_prop(
            Vec3::ZERO,
            Vec3::ONE,
            floor_mesh,
            Color::rgba8(55, 62, 74, 255),
            0.05,
            0.72,
        );

        let hero_pos = Vec3::new(0.0, 0.5, 2.6);
        let hero = ctx.spawn_pbr_prop(hero_pos, Vec3::ONE, 0, Color::CYAN, 0.35, 0.25);

        let specs = [
            (Vec3::new(-3.6, 0.75, -1.2), "ALPHA ORB", Color::GOLD),
            (Vec3::new(-1.2, 0.75, -2.2), "BETA ORB", Color::SKYBLUE),
            (Vec3::new(1.2, 0.75, -2.2), "GAMMA ORB", Color::LIME),
            (Vec3::new(3.6, 0.75, -1.2), "DELTA ORB", Color::PINK),
        ];
        let mut nodes = Vec::with_capacity(specs.len());
        for (pos, name, color) in specs {
            let e = ctx.spawn_pbr_prop(pos, Vec3::ONE, sphere_mesh, color, 0.65, 0.18);
            nodes.push(PickableNode {
                entity: e,
                base_pos: pos,
                radius: 0.65,
                name,
                color,
                bounce_t: 1.0,
            });
        }

        Self {
            hero,
            hero_pos,
            nodes,
            selected: Some(0),
            prev_lmb: false,
        }
    }

    fn update(&mut self, ctx: &mut EngineContext, dt: f32) {
        if ctx.is_key_down(KeyCode::Escape) {
            ctx.request_quit();
            return;
        }

        let mut move_xz = Vec3::ZERO;
        if ctx.is_key_down(KeyCode::KeyW) || ctx.is_key_down(KeyCode::ArrowUp) {
            move_xz.z -= 1.0;
        }
        if ctx.is_key_down(KeyCode::KeyS) || ctx.is_key_down(KeyCode::ArrowDown) {
            move_xz.z += 1.0;
        }
        if ctx.is_key_down(KeyCode::KeyA) || ctx.is_key_down(KeyCode::ArrowLeft) {
            move_xz.x -= 1.0;
        }
        if ctx.is_key_down(KeyCode::KeyD) || ctx.is_key_down(KeyCode::ArrowRight) {
            move_xz.x += 1.0;
        }
        if move_xz.length_sq() > 0.0 {
            self.hero_pos += move_xz.normalize_or_zero() * (4.5 * dt);
            if let Some(tr) = ctx.world.transforms.get_mut(self.hero) {
                tr.position = self.hero_pos;
            }
        }

        let ray = ctx.screen_ray(ctx.mouse_pos());
        let mut hovered_idx: Option<(usize, f32)> = None;
        for (idx, n) in self.nodes.iter().enumerate() {
            if let Some(t) = ray.intersect_sphere(n.base_pos, n.radius * 1.15) {
                if hovered_idx.is_none_or(|(_, best_t)| t < best_t) {
                    hovered_idx = Some((idx, t));
                }
            }
        }

        let lmb = ctx.is_mouse_down(MouseButton::Left);
        if lmb && !self.prev_lmb {
            if let Some((idx, _)) = hovered_idx {
                self.selected = Some(idx);
                self.nodes[idx].bounce_t = 0.0;
            }
        }
        self.prev_lmb = lmb;

        ctx.canvas_2d.text(
            "3D RAYCAST OBJECT PICKING & 2D WORLD LABELS (WASD CUBE | LMB CLICK ORBS)",
            Vec2::new(24.0, 20.0),
            17.0,
            Color::RAYWHITE,
        );

        let mut hud_markers = Vec::new();
        for (idx, node) in self.nodes.iter_mut().enumerate() {
            node.bounce_t = (node.bounce_t + dt * 1.5).min(1.0);
            let lift = (1.0 - Ease::BounceOut.sample(node.bounce_t)) * 1.15;
            let cur_pos = node.base_pos + Vec3::Y * lift;
            if let Some(tr) = ctx.world.transforms.get_mut(node.entity) {
                tr.position = cur_pos;
            }
            hud_markers.push((
                idx,
                cur_pos,
                node.name,
                node.color,
                hovered_idx.map(|h| h.0) == Some(idx),
                self.selected == Some(idx),
            ));
        }

        for (_idx, world_pos, name, col, is_hov, is_sel) in hud_markers {
            if let Some(screen_pt) = ctx.world_to_screen(world_pos + Vec3::Y * 0.95) {
                if is_sel || is_hov {
                    ctx.canvas_2d.circle_stroke(
                        screen_pt + Vec2::new(0.0, 42.0),
                        if is_sel { 36.0 } else { 28.0 },
                        2.5,
                        if is_sel { Color::GOLD } else { Color::WHITE },
                    );
                }
                ctx.canvas_2d
                    .text(name, screen_pt - Vec2::new(42.0, 8.0), 14.0, col);
            }
        }
    }
}

fn main() {
    monorok_examples::run_example::<CoreInputPicking3D>(
        "Monorok Example [3D] — Core Input & Raycast Object Picking",
    );
}
