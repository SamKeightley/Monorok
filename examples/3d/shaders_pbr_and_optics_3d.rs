#![forbid(unsafe_code)]
//! 3D Counterpart to `palettes_and_postfx_2d` (inspired by `raylib/examples/shaders`:
//! `shaders_basic_pbr` and `shaders_postprocessing`, upgraded to hardware ray tracing, Cauchy
//! spectral glass, Airy thin-film iridescence, and Monorok's 4 `ArtStyleMode`s!).
//!
//! Run with: `cargo run --release -p monorok-examples --example shaders_pbr_and_optics_3d`

use monorok::input::InputEvent;
use monorok::prelude::*;

#[derive(Debug)]
struct ShadersPbrOptics3D {
    knot: Entity,
    time_sec: f32,
}

impl Game for ShadersPbrOptics3D {
    fn setup(ctx: &mut EngineContext) -> Self {
        ctx.environment.camera_eye = Vec3::new(0.0, 3.2, 7.6);
        ctx.environment.camera_target = Vec3::new(0.0, 1.1, 0.0);

        let floor_id = ctx
            .assets
            .register_mesh(RuntimeMeshAsset::plane(18.0, 14.0, 2, 2));
        let sphere_id = ctx
            .assets
            .register_mesh(RuntimeMeshAsset::uv_sphere(0.46, 22, 36));
        let knot_id = ctx
            .assets
            .register_mesh(RuntimeMeshAsset::trefoil_knot(0.95, 0.14, 96, 16));

        let checker = ProceduralImage::checkerboard(
            128,
            128,
            8,
            8,
            Color::rgba8(225, 222, 214, 255),
            Color::rgba8(52, 58, 70, 255),
        );
        let checker_tex = ctx.register_image(&checker);
        let floor_mat = ctx.assets.register_material(RuntimeMaterialDesc {
            base_color: [1.0, 1.0, 1.0, 1.0],
            roughness: 0.35,
            metallic: 0.05,
            uv_scale: 4.0,
            albedo_texture: Some(checker_tex),
            ..RuntimeMaterialDesc::default()
        });
        let _ = ctx.spawn_mesh_with_material(Vec3::ZERO, Vec3::ONE, floor_id, floor_mat);

        // 5x2 Roughness x Metallic PBR calibration matrix!
        for row in 0..2 {
            let metallic = row as f32;
            for col in 0..5 {
                let roughness = 0.05 + (col as f32 / 4.0) * 0.85;
                let x = ((col as f32) - 2.0) * 1.28;
                let y = 0.55 + (row as f32) * 1.15;
                let _ = ctx.spawn_pbr_prop(
                    Vec3::new(x, y, -1.6),
                    Vec3::ONE,
                    sphere_id,
                    Color::GOLD,
                    metallic,
                    roughness,
                );
            }
        }

        // Foreground Cauchy dispersive glass sphere + thin-film iridescent trefoil knot!
        let glass_mat = ctx
            .assets
            .register_material(RuntimeMaterialDesc::dielectric_glass(
                [0.96, 0.99, 1.0],
                1.52,
                0.03,
                0.05,
            ));
        let _ = ctx.spawn_mesh_with_material(
            Vec3::new(-1.5, 0.85, 1.4),
            Vec3::splat(1.35),
            sphere_id,
            glass_mat,
        );

        let irid_mat = ctx
            .assets
            .register_material(RuntimeMaterialDesc::iridescent_metal(
                [0.88, 0.94, 1.0],
                0.06,
                0.85,
                480.0,
            ));
        let knot =
            ctx.spawn_mesh_with_material(Vec3::new(1.5, 1.05, 1.4), Vec3::ONE, knot_id, irid_mat);

        Self {
            knot,
            time_sec: 0.0,
        }
    }

    fn update(&mut self, ctx: &mut EngineContext, dt: f32) {
        if ctx.is_key_down(KeyCode::Escape) {
            ctx.request_quit();
            return;
        }
        self.time_sec += dt;

        for ev in ctx.input_events().to_vec() {
            if let InputEvent::TextInput(ch) = ev {
                match ch.to_ascii_lowercase() {
                    'y' => ctx.environment.art_style = ctx.environment.art_style.next(),
                    'm' => {
                        ctx.environment.weather_mode = ctx.environment.weather_mode.next();
                        ctx.environment.weather_intensity =
                            if ctx.environment.weather_mode == WeatherMode::Clear {
                                0.0
                            } else {
                                0.82
                            };
                    }
                    't' => ctx.environment.tonemap_mode = ctx.environment.tonemap_mode.next(),
                    _ => {}
                }
            }
        }

        if let Some(tr) = ctx.world.transforms.get_mut(self.knot) {
            tr.rotation = Quat::from_rotation_y(self.time_sec * 0.9);
        }

        ctx.canvas_2d.text(
            format!(
                "3D PBR, CAUCHY GLASS & ART STYLES | [Y] ART: {} | [M] WEATHER: {} | [T] {}",
                ctx.environment.art_style.label(),
                ctx.environment.weather_mode.label(),
                ctx.environment.tonemap_mode.label()
            ),
            Vec2::new(24.0, 20.0),
            16.0,
            Color::RAYWHITE,
        );
    }
}

fn main() {
    monorok_examples::run_example::<ShadersPbrOptics3D>(
        "Monorok Example [3D] — Ray-Traced PBR, Glass Optics & Art Styles",
    );
}
