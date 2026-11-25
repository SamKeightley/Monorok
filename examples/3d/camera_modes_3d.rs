#![forbid(unsafe_code)]
//! 3D Counterpart to `camera_platformer_2d` (inspired by `raylib/examples/core`:
//! `core_3d_camera_free` and `core_3d_camera_first_person`).
//!
//! Switch live between `1` Orbital, `2` Free-Fly, `3` First-Person, `4` Third-Person, and
//! `5` RTS Pan/Zoom using the built-in [`CameraRig3D`] controller!
//!
//! Run with: `cargo run --release -p monorok-examples --example camera_modes_3d`

use monorok::prelude::*;

#[derive(Debug)]
struct CameraModes3D {
    rig: CameraRig3D,
    avatar: Entity,
    time_sec: f32,
}

impl Game for CameraModes3D {
    fn setup(ctx: &mut EngineContext) -> Self {
        let floor_id = ctx
            .assets
            .register_mesh(RuntimeMeshAsset::plane(22.0, 22.0, 4, 4));
        let col_id = ctx
            .assets
            .register_mesh(RuntimeMeshAsset::cylinder(0.45, 3.6, 24));
        let sphere_id = ctx
            .assets
            .register_mesh(RuntimeMeshAsset::uv_sphere(0.55, 18, 28));

        let _ = ctx.spawn_pbr_prop(
            Vec3::ZERO,
            Vec3::ONE,
            floor_id,
            Color::rgba8(180, 176, 166, 255),
            0.04,
            0.65,
        );

        for i in -2..=2 {
            let z = (i as f32) * 3.6;
            let _ = ctx.spawn_pbr_prop(
                Vec3::new(-4.8, 1.8, z),
                Vec3::ONE,
                col_id,
                Color::BEIGE,
                0.08,
                0.55,
            );
            let _ = ctx.spawn_pbr_prop(
                Vec3::new(4.8, 1.8, z),
                Vec3::ONE,
                col_id,
                Color::SKYBLUE,
                0.08,
                0.55,
            );
        }

        let avatar_pos = Vec3::new(0.0, 0.55, 0.0);
        let avatar = ctx.spawn_pbr_prop(avatar_pos, Vec3::ONE, sphere_id, Color::GOLD, 0.85, 0.16);
        let rig = CameraRig3D::orbit(avatar_pos, 8.5, 0.4, -0.45);
        ctx.apply_camera_rig(&rig);

        Self {
            rig,
            avatar,
            time_sec: 0.0,
        }
    }

    fn update(&mut self, ctx: &mut EngineContext, dt: f32) {
        if ctx.is_key_down(KeyCode::Escape) {
            ctx.request_quit();
            return;
        }
        self.time_sec += dt;

        for (key, mode) in [
            (KeyCode::Digit1, CameraRigMode3D::Orbit),
            (KeyCode::Digit2, CameraRigMode3D::FreeFly),
            (KeyCode::Digit3, CameraRigMode3D::FirstPerson),
            (KeyCode::Digit4, CameraRigMode3D::ThirdPerson),
            (KeyCode::Digit5, CameraRigMode3D::RtsPanZoom),
        ] {
            if ctx.key_just_pressed(key) {
                if mode == CameraRigMode3D::FreeFly {
                    self.rig.eye = ctx.environment.camera_eye;
                } else if mode == CameraRigMode3D::RtsPanZoom {
                    self.rig.pitch = self.rig.pitch.min(-0.65);
                }
                self.rig.mode = mode;
            }
        }

        let rmb = ctx.is_mouse_down(MouseButton::Right);
        ctx.set_cursor_locked(rmb);
        if rmb {
            self.rig.rotate_mouse(ctx.mouse_delta());
        } else if self.rig.mode == CameraRigMode3D::Orbit {
            self.rig.yaw += 0.55 * dt;
        }
        self.rig.zoom_wheel(ctx.scroll_delta(), 2.5, 18.0);

        let vertical = ctx.axis_1d(KeyCode::KeyQ, KeyCode::KeyE);
        self.rig.step(ctx.wasd_or_arrows_2d(), vertical, dt);
        ctx.apply_camera_rig(&self.rig);

        if let Some(tr) = ctx.world.transforms.get_mut(self.avatar) {
            tr.position = Vec3::new(self.rig.focus.x, 0.55, self.rig.focus.z);
        }

        ctx.canvas_2d.text(
            format!(
                "3D CAMERA RIGS | [1-5] {} | WASD/QE MOVE | RMB LOOK | WHEEL ZOOM",
                self.rig.mode.label()
            ),
            Vec2::new(24.0, 20.0),
            17.0,
            Color::RAYWHITE,
        );
    }
}

fn main() {
    monorok_examples::run_example::<CameraModes3D>("Monorok Example [3D] — Multi-Mode Camera Rigs");
}
