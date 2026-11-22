//! 3D fly/orbit viewport camera, gizmo mode, and Reverse-Z ray picking (`TOOL-003`).

use monorok_core::{Mat4, Quat, Vec2, Vec3};
use monorok_scene::Scene;

/// Active 3D transform manipulation gizmo mode (`TOOL-003`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum GizmoMode {
    #[default]
    Select,
    Translate,
    Rotate,
    Scale,
}

/// World-space picking ray emitted from the 3D editor viewport (`TOOL-003`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ray3D {
    pub origin: Vec3,
    pub direction: Vec3,
}

impl Ray3D {
    /// Returns the nearest non-negative ray parameter `t` intersecting sphere `(center, radius)`.
    #[must_use]
    pub fn intersect_sphere(self, center: Vec3, radius: f32) -> Option<f32> {
        let oc = self.origin - center;
        let b = oc.dot(self.direction);
        let c = oc.dot(oc) - radius * radius;
        let disc = b * b - c;
        if disc < 0.0 {
            return None;
        }
        let sqrt_d = disc.sqrt();
        let t0 = -b - sqrt_d;
        let t1 = -b + sqrt_d;
        if t0 >= 0.0 {
            Some(t0)
        } else if t1 >= 0.0 {
            Some(t1)
        } else {
            None
        }
    }
}

/// Interactive right-handed `+Y`-up, `-Z`-forward 3D editor viewport camera (`TOOL-003`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EditorViewportCamera {
    pub eye: Vec3,
    pub yaw_rad: f32,
    pub pitch_rad: f32,
    pub fov_y_rad: f32,
    pub z_near: f32,
}

impl Default for EditorViewportCamera {
    fn default() -> Self {
        Self {
            eye: Vec3::new(0.0, 3.0, 10.0),
            yaw_rad: 0.0,
            pitch_rad: -0.15,
            fov_y_rad: std::f32::consts::FRAC_PI_3,
            z_near: 0.1,
        }
    }
}

impl EditorViewportCamera {
    #[must_use]
    pub fn orientation(&self) -> Quat {
        let q_yaw = Quat::from_rotation_y(self.yaw_rad);
        let q_pitch = Quat::from_axis_angle(Vec3::X, self.pitch_rad);
        (q_yaw * q_pitch).normalize()
    }

    #[must_use]
    pub fn forward(&self) -> Vec3 {
        self.orientation() * Vec3::NEG_Z
    }

    #[must_use]
    pub fn right(&self) -> Vec3 {
        self.orientation() * Vec3::X
    }

    #[must_use]
    pub fn up(&self) -> Vec3 {
        self.orientation() * Vec3::Y
    }

    /// Translates the camera in fly-mode along local right/up/forward axes (`TOOL-003`).
    pub fn fly_move(&mut self, local_delta: Vec3) {
        self.eye +=
            self.right() * local_delta.x + Vec3::Y * local_delta.y + self.forward() * local_delta.z;
    }

    /// Orbits around `pivot` at `distance` after applying `delta_yaw` / `delta_pitch` (`TOOL-003`).
    pub fn orbit_around(&mut self, pivot: Vec3, distance: f32, delta_yaw: f32, delta_pitch: f32) {
        self.yaw_rad += delta_yaw;
        self.pitch_rad = (self.pitch_rad + delta_pitch).clamp(-1.50, 1.50);
        self.eye = pivot - self.forward() * distance.max(0.25);
    }

    #[must_use]
    pub fn view_matrix(&self) -> Mat4 {
        Mat4::look_at_rh(self.eye, self.eye + self.forward(), Vec3::Y)
    }

    #[must_use]
    pub fn projection_matrix(&self, aspect_ratio: f32) -> Mat4 {
        Mat4::perspective_infinite_reverse_z_rh(self.fov_y_rad, aspect_ratio, self.z_near)
    }

    /// Unprojects normalized viewport UV (`[0, 1]^2`, top-left `(0, 0)`) into a world-space [`Ray3D`].
    #[must_use]
    pub fn screen_uv_to_world_ray(&self, uv: Vec2, aspect_ratio: f32) -> Ray3D {
        let ndc_x = uv.x * 2.0 - 1.0;
        let ndc_y = 1.0 - uv.y * 2.0;
        let half_h = (self.fov_y_rad * 0.5).tan();
        let half_w = half_h * aspect_ratio.max(1e-4);

        let dir_world =
            (self.forward() + self.right() * (ndc_x * half_w) + self.up() * (ndc_y * half_h))
                .normalize_or_zero();
        Ray3D {
            origin: self.eye,
            direction: dir_world,
        }
    }

    /// Picks the closest active non-root [`Scene`] node hit by a viewport ray (`TOOL-003`).
    #[must_use]
    pub fn pick_scene_node(
        &self,
        scene: &Scene,
        uv: Vec2,
        aspect_ratio: f32,
        pick_radius: f32,
    ) -> Option<u32> {
        let ray = self.screen_uv_to_world_ray(uv, aspect_ratio);
        let mut best: Option<(u32, f32)> = None;
        for node in scene.nodes().iter().skip(1) {
            if !node.active {
                continue;
            }
            let scale_max = node
                .world_transform
                .scale
                .x
                .max(node.world_transform.scale.y)
                .max(node.world_transform.scale.z)
                .max(0.25);
            if let Some(t) =
                ray.intersect_sphere(node.world_transform.position, pick_radius * scale_max)
            {
                if best.is_none_or(|(_, best_t)| t < best_t) {
                    best = Some((node.id, t));
                }
            }
        }
        best.map(|(id, _)| id)
    }
}
