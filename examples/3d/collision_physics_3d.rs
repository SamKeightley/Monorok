#![forbid(unsafe_code)]
//! 3D Counterpart to `collision_arena_2d` (inspired by `raylib/examples/models/models_box_collisions`,
//! upgraded with zero-clone `EngineContext::spawn_pbr_rigid_body` 6-DOF `monorok-physics` dynamics & modal audio!).
//!
//! Run with: `cargo run --release -p monorok-examples --example collision_physics_3d`

use monorok::prelude::*;

#[derive(Debug)]
struct CollisionPhysics3D {
    sphere_mesh: u32,
    body_count: usize,
    spawn_cooldown: f32,
}

impl Game for CollisionPhysics3D {
    fn setup(ctx: &mut EngineContext) -> Self {
        ctx.environment.camera_eye = Vec3::new(0.0, 5.2, 9.8);
        ctx.environment.camera_target = Vec3::new(0.0, 1.4, 0.0);

        let floor_mesh = ctx
            .assets
            .register_mesh(RuntimeMeshAsset::plane(18.0, 18.0, 2, 2));
        let sphere_mesh = ctx
            .assets
            .register_mesh(RuntimeMeshAsset::uv_sphere(0.42, 18, 28));
        let _ = ctx.spawn_pbr_prop(
            Vec3::ZERO,
            Vec3::ONE,
            floor_mesh,
            Color::rgba8(58, 65, 78, 255),
            0.05,
            0.68,
        );

        let _ground = ctx.physics_mut().add_body(RigidBodyDesc {
            position: Vec3::new(0.0, -1.0, 0.0),
            velocity: Vec3::ZERO,
            half_extents: Vec3::new(14.0, 1.0, 14.0),
            inv_mass: 0.0,
            restitution: 0.55,
            friction: 0.55,
        });

        let mut body_count = 0usize;
        for row in 0..3 {
            let count = 3 - row;
            for col in 0..count {
                let x = ((col as f32) - (count as f32 - 1.0) * 0.5) * 1.12;
                let y = 0.52 + (row as f32) * 1.04;
                let pos = Vec3::new(x, y, -1.2);
                let col_tint = Color::from_hsv((row * 95 + col * 35) as f32, 0.78, 0.95);
                let _ = ctx.spawn_pbr_rigid_body(
                    RigidBodyDesc {
                        position: pos,
                        velocity: Vec3::ZERO,
                        half_extents: Vec3::splat(0.49),
                        inv_mass: 1.0 / 3.0,
                        restitution: 0.35,
                        friction: 0.60,
                    },
                    ColliderShape::Box {
                        half_extents: Vec3::splat(0.49),
                    },
                    Vec3::splat(0.98),
                    0,
                    col_tint,
                    0.25,
                    0.38,
                );
                body_count += 1;
            }
        }

        Self {
            sphere_mesh,
            body_count,
            spawn_cooldown: 0.0,
        }
    }

    fn fixed_update(&mut self, ctx: &mut EngineContext, dt: f32) {
        self.spawn_cooldown = (self.spawn_cooldown - dt).max(0.0);
        if (ctx.is_key_down(KeyCode::Space) || ctx.is_mouse_down(MouseButton::Left))
            && self.spawn_cooldown <= 0.0
            && self.body_count < 40
        {
            self.spawn_cooldown = 0.22;
            let ray = ctx.screen_ray(ctx.mouse_pos());
            let start = ctx.environment.camera_eye + ray.direction * 1.5;
            let _ = ctx.spawn_pbr_rigid_body(
                RigidBodyDesc {
                    position: start,
                    velocity: ray.direction * 16.0,
                    half_extents: Vec3::splat(0.42),
                    inv_mass: 1.0 / 5.0,
                    restitution: 0.65,
                    friction: 0.25,
                },
                ColliderShape::Sphere { radius: 0.42 },
                Vec3::ONE,
                self.sphere_mesh,
                Color::GOLD,
                0.90,
                0.12,
            );
            self.body_count += 1;
        }
    }

    fn update(&mut self, ctx: &mut EngineContext, _dt: f32) {
        if ctx.is_key_down(KeyCode::Escape) {
            ctx.request_quit();
            return;
        }
        ctx.canvas_2d.text(
            format!(
                "3D 6-DOF PHYSICS COLLISIONS & MODAL IMPACT AUDIO | BODIES: {} | LMB/SPACE FIRE ORB",
                self.body_count
            ),
            Vec2::new(24.0, 20.0),
            17.0,
            Color::RAYWHITE,
        );
    }
}

fn main() {
    monorok_examples::run_example::<CollisionPhysics3D>(
        "Monorok Example [3D] — 6-DOF Rigid-Body Collisions & Modal Audio",
    );
}
