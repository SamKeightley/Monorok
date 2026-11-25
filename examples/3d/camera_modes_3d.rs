#![forbid(unsafe_code)]
//! 3D Counterpart to `camera_platformer_2d` (inspired by `raylib/examples/core`:
//! `core_3d_camera_free` and `core_3d_camera_first_person`).
//!
//! Switch live between `1` Orbital, `2` Free-Fly, `3` First-Person, and `4` Third-Person Follow
//! cameras exploring a sunlit columned courtyard!
//!
//! Run with: `cargo run --release -p monorok-examples --example camera_modes_3d`

use monorok::input::InputEvent;
use monorok::prelude::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CameraMode3D {
    Orbital,
    FreeFly,
    FirstPerson,
    ThirdPerson,
}

impl CameraMode3D {
    const fn label(self) -> &'static str {
        match self {
            Self::Orbital => "1 ORBITAL",
            Self::FreeFly => "2 FREE FLY",
            Self::FirstPerson => "3 FIRST PERSON",
            Self::ThirdPerson => "4 THIRD PERSON",
        }
    }
}

#[derive(Debug)]
struct CameraModes3D {
    mode: CameraMode3D,
    avatar: Entity,
    avatar_pos: Vec3,
    yaw: f32,
    pitch: f32,
    orbit_dist: f32,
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

        Self {
            mode: CameraMode3D::Orbital,
            avatar,
            avatar_pos,
            yaw: 0.4,
            pitch: -0.28,
            orbit_dist: 8.5,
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
                match ch {
                    '1' => self.mode = CameraMode3D::Orbital,
                    '2' => self.mode = CameraMode3D::FreeFly,
                    '3' => self.mode = CameraMode3D::FirstPerson,
                    '4' => self.mode = CameraMode3D::ThirdPerson,
                    _ => {}
                }
            }
        }

        let rmb = ctx.is_mouse_down(MouseButton::Right);
        ctx.set_cursor_locked(rmb);
        if rmb {
            let (dx, dy) = ctx.mouse_delta();
            self.yaw += dx * 0.0035;
            self.pitch = (self.pitch - dy * 0.0035).clamp(-1.35, 1.35);
        }
        let wheel = ctx.scroll_delta();
        if wheel.abs() > 0.01 {
            self.orbit_dist = (self.orbit_dist - wheel * 0.7).clamp(2.5, 18.0);
        }

        let (sp, cp) = self.pitch.sin_cos();
        let (sy, cy) = self.yaw.sin_cos();
        let fwd = Vec3::new(sy * cp, sp, -cy * cp).normalize_or_zero();
        let flat_fwd = Vec3::new(sy, 0.0, -cy).normalize_or_zero();
        let right = flat_fwd.cross(Vec3::Y).normalize_or_zero();

        let mut wish = Vec3::ZERO;
        if ctx.is_key_down(KeyCode::KeyW) {
            wish += if self.mode == CameraMode3D::FreeFly {
                fwd
            } else {
                flat_fwd
            };
        }
        if ctx.is_key_down(KeyCode::KeyS) {
            wish -= if self.mode == CameraMode3D::FreeFly {
                fwd
            } else {
                flat_fwd
            };
        }
        if ctx.is_key_down(KeyCode::KeyD) {
            wish += right;
        }
        if ctx.is_key_down(KeyCode::KeyA) {
            wish -= right;
        }

        match self.mode {
            CameraMode3D::Orbital => {
                let a = self.time_sec * 0.55 + self.yaw;
                ctx.environment.camera_eye = self.avatar_pos
                    + Vec3::new(a.sin() * self.orbit_dist, 4.2, a.cos() * self.orbit_dist);
                ctx.environment.camera_target = self.avatar_pos + Vec3::Y * 0.6;
            }
            CameraMode3D::FreeFly => {
                if wish.length_sq() > 0.0 {
                    ctx.environment.camera_eye += wish.normalize_or_zero() * (7.0 * dt);
                }
                ctx.environment.camera_target = ctx.environment.camera_eye + fwd * 6.0;
            }
            CameraMode3D::FirstPerson => {
                if wish.length_sq() > 0.0 {
                    self.avatar_pos += wish.normalize_or_zero() * (5.5 * dt);
                }
                ctx.environment.camera_eye = self.avatar_pos + Vec3::Y * 1.15;
                ctx.environment.camera_target = ctx.environment.camera_eye + fwd * 6.0;
            }
            CameraMode3D::ThirdPerson => {
                if wish.length_sq() > 0.0 {
                    self.avatar_pos += wish.normalize_or_zero() * (5.5 * dt);
                }
                ctx.environment.camera_eye =
                    self.avatar_pos - fwd * (self.orbit_dist * 0.65) + Vec3::Y * 2.2;
                ctx.environment.camera_target = self.avatar_pos + Vec3::Y * 0.8;
            }
        }

        if let Some(tr) = ctx.world.transforms.get_mut(self.avatar) {
            tr.position = self.avatar_pos;
        }

        ctx.canvas_2d.text(
            format!(
                "3D CAMERA RIGS | ACTIVE: {} | [1-4] MODE | WASD MOVE | RMB LOOK | WHEEL ZOOM",
                self.mode.label()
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
