#![forbid(unsafe_code)]
//! 3D Counterpart to `shapes_and_splines_2d` (inspired by `raylib/examples/models/models_mesh_generation`).
//!
//! Showcases all built-in parametric `RuntimeMeshAsset` generators (`plane`, `cuboid`, `uv_sphere`,
//! `hemisphere`, `cylinder`, `cone`, `torus`, `trefoil_knot`, and `heightmap`)!
//!
//! Run with: `cargo run --release -p monorok-examples --example models_mesh_generation_3d`

use monorok::prelude::*;

#[derive(Debug)]
struct ModelsMeshGen3D {
    spinning: Vec<(Entity, Vec3, &'static str)>,
    time_sec: f32,
}

impl Game for ModelsMeshGen3D {
    fn setup(ctx: &mut EngineContext) -> Self {
        ctx.environment.camera_eye = Vec3::new(0.0, 5.4, 9.6);
        ctx.environment.camera_target = Vec3::new(0.0, 0.9, -0.5);

        let floor_id = ctx
            .assets
            .register_mesh(RuntimeMeshAsset::plane(20.0, 14.0, 2, 2));
        let _ = ctx.spawn_pbr_prop(
            Vec3::ZERO,
            Vec3::ONE,
            floor_id,
            Color::rgba8(50, 56, 66, 255),
            0.04,
            0.70,
        );

        let mut heights = Vec::with_capacity(16 * 16);
        for z in 0..16 {
            for x in 0..16 {
                let fx = (x as f32 / 15.0) * std::f32::consts::TAU;
                let fz = (z as f32 / 15.0) * std::f32::consts::TAU;
                heights.push(0.5 + 0.5 * (fx.sin() * fz.cos()));
            }
        }

        let catalog: [(&str, RuntimeMeshAsset, Vec3, Color); 8] = [
            (
                "CUBOID",
                RuntimeMeshAsset::cuboid(1.0, 1.0, 1.0),
                Vec3::new(-4.8, 1.15, 1.5),
                Color::SKYBLUE,
            ),
            (
                "UV SPHERE",
                RuntimeMeshAsset::uv_sphere(0.65, 22, 32),
                Vec3::new(-1.6, 1.15, 1.5),
                Color::GOLD,
            ),
            (
                "HEMISPHERE",
                RuntimeMeshAsset::hemisphere(0.72, 14, 28),
                Vec3::new(1.6, 0.85, 1.5),
                Color::LIME,
            ),
            (
                "CYLINDER",
                RuntimeMeshAsset::cylinder(0.52, 1.25, 28),
                Vec3::new(4.8, 1.15, 1.5),
                Color::ORANGE,
            ),
            (
                "CONE",
                RuntimeMeshAsset::cone(0.62, 1.35, 28),
                Vec3::new(-4.8, 1.15, -2.0),
                Color::PINK,
            ),
            (
                "TORUS",
                RuntimeMeshAsset::torus(0.56, 0.22, 36, 18),
                Vec3::new(-1.6, 1.15, -2.0),
                Color::CYAN,
            ),
            (
                "TREFOIL KNOT",
                RuntimeMeshAsset::trefoil_knot(0.85, 0.12, 96, 14),
                Vec3::new(1.6, 1.25, -2.0),
                Color::PURPLE,
            ),
            (
                "HEIGHTMAP",
                RuntimeMeshAsset::heightmap(&heights, 16, 16, Vec3::new(1.6, 0.65, 1.6)),
                Vec3::new(4.8, 0.65, -2.0),
                Color::GREEN,
            ),
        ];

        let mut spinning = Vec::with_capacity(catalog.len());
        for (label, mesh, pos, col) in catalog {
            let mid = ctx.assets.register_mesh(mesh);
            let e = ctx.spawn_pbr_prop(pos, Vec3::ONE, mid, col, 0.45, 0.24);
            spinning.push((e, pos, label));
        }

        Self {
            spinning,
            time_sec: 0.0,
        }
    }

    fn update(&mut self, ctx: &mut EngineContext, dt: f32) {
        if ctx.is_key_down(KeyCode::Escape) {
            ctx.request_quit();
            return;
        }
        self.time_sec += dt;

        ctx.canvas_2d.text(
            "3D PARAMETRIC MESH GENERATORS (CUBOID, SPHERE, DOME, CONE, TORUS, KNOT, HEIGHTMAP)",
            Vec2::new(24.0, 20.0),
            16.5,
            Color::RAYWHITE,
        );

        for &(e, base_pos, label) in &self.spinning {
            if let Some(tr) = ctx.world.transforms.get_mut(e) {
                tr.rotation = Quat::from_rotation_y(self.time_sec * 0.85)
                    * Quat::from_axis_angle(Vec3::X, (self.time_sec * 0.5).sin() * 0.25);
            }
            if let Some(px) = ctx.world_to_screen(base_pos + Vec3::Y * 1.05) {
                ctx.canvas_2d
                    .text(label, px - Vec2::new(38.0, 0.0), 13.5, Color::GOLD);
            }
        }
    }
}

fn main() {
    monorok_examples::run_example::<ModelsMeshGen3D>(
        "Monorok Example [3D] — Parametric Mesh Generation Gallery",
    );
}
