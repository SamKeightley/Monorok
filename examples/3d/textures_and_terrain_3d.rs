#![forbid(unsafe_code)]
//! 3D Counterpart to `textures_and_particles_2d` (inspired by `raylib/examples/models/models_heightmap`).
//!
//! Combines `ProceduralImage` textures (`voronoi_cellular` & `checkerboard`) with a smooth-normal
//! 3D `RuntimeMeshAsset::heightmap` terrain and orbiting golden sun!
//!
//! Run with: `cargo run --release -p monorok-examples --example textures_and_terrain_3d`

use monorok::prelude::*;

#[derive(Debug)]
struct TexturesAndTerrain3D {
    beacon: Entity,
    time_sec: f32,
}

impl Game for TexturesAndTerrain3D {
    fn setup(ctx: &mut EngineContext) -> Self {
        ctx.environment.camera_eye = Vec3::new(0.0, 6.4, 10.8);
        ctx.environment.camera_target = Vec3::new(0.0, 0.8, 0.0);
        ctx.environment.weather_mode = WeatherMode::GoldenHour;
        ctx.environment.weather_intensity = 0.65;

        let terrain_img = ProceduralImage::voronoi_cellular(128, 128, 16, 42).tinted(Color::LIME);
        let checker_img = ProceduralImage::checkerboard(128, 128, 8, 8, Color::GOLD, Color::SLATE);
        let terrain_tex = ctx.register_image(&terrain_img);
        let checker_tex = ctx.register_image(&checker_img);

        let cols = 40usize;
        let rows = 40usize;
        let mut heights = Vec::with_capacity(cols * rows);
        for z in 0..rows {
            let fz = (z as f32 / (rows - 1) as f32) * 2.0 - 1.0;
            for x in 0..cols {
                let fx = (x as f32 / (cols - 1) as f32) * 2.0 - 1.0;
                let ridge = ((fx * 3.8).sin() * (fz * 3.8).cos()) * 0.45
                    + ((fx * 7.5 + fz * 5.0).sin()) * 0.16;
                heights.push((0.5 + ridge).clamp(0.0, 1.0));
            }
        }

        let hm_mesh = ctx.assets.register_mesh(RuntimeMeshAsset::heightmap(
            &heights,
            cols,
            rows,
            Vec3::new(15.0, 2.2, 15.0),
        ));
        let hm_mat = ctx.assets.register_material(RuntimeMaterialDesc {
            base_color: [1.0, 1.0, 1.0, 1.0],
            roughness: 0.68,
            metallic: 0.04,
            uv_scale: 4.0,
            albedo_texture: Some(terrain_tex),
            ..RuntimeMaterialDesc::default()
        });
        let _ = ctx.spawn_mesh_with_material(Vec3::new(0.0, -0.4, 0.0), Vec3::ONE, hm_mesh, hm_mat);

        let torus_mesh = ctx
            .assets
            .register_mesh(RuntimeMeshAsset::torus(1.1, 0.34, 42, 20));
        let torus_mat = ctx.assets.register_material(RuntimeMaterialDesc {
            base_color: [1.0, 1.0, 1.0, 1.0],
            roughness: 0.22,
            metallic: 0.65,
            uv_scale: 2.0,
            albedo_texture: Some(checker_tex),
            ..RuntimeMaterialDesc::default()
        });
        let beacon = ctx.spawn_mesh_with_material(
            Vec3::new(0.0, 2.6, 0.0),
            Vec3::ONE,
            torus_mesh,
            torus_mat,
        );

        Self {
            beacon,
            time_sec: 0.0,
        }
    }

    fn update(&mut self, ctx: &mut EngineContext, dt: f32) {
        if ctx.is_key_down(KeyCode::Escape) {
            ctx.request_quit();
            return;
        }
        self.time_sec += dt;

        let orbit = self.time_sec * 0.25;
        ctx.environment.camera_eye = Vec3::new(orbit.sin() * 11.0, 6.2, orbit.cos() * 11.0);
        if let Some(tr) = ctx.world.transforms.get_mut(self.beacon) {
            tr.rotation =
                Quat::from_rotation_y(self.time_sec * 1.1) * Quat::from_axis_angle(Vec3::X, 0.55);
        }

        ctx.canvas_2d.text(
            "3D PROCEDURAL VORONOI HEIGHTMAP TERRAIN & TEXTURED TORUS MONUMENT",
            Vec2::new(24.0, 20.0),
            17.0,
            Color::RAYWHITE,
        );
    }
}

fn main() {
    monorok_examples::run_example::<TexturesAndTerrain3D>(
        "Monorok Example [3D] — Procedural Textures & Heightmap Terrain",
    );
}
