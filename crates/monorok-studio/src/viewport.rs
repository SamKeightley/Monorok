//! 3D fly/orbit viewport camera, per-axis/planar gizmo ray-picking & snapping, marquee
//! projection, and Reverse-Z ray picking (`TOOL-003`).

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

/// Specific 3D axis or planar handle picked on the viewport transform gizmo (`TOOL-003`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum GizmoAxis {
    #[default]
    None,
    AxisX,
    AxisY,
    AxisZ,
    PlaneXZ,
}

/// Grid, angular, and scale snapping configuration for Studio gizmos (`TOOL-003`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GizmoSnapSettings {
    pub enabled: bool,
    pub translate_step: f32,
    pub rotate_rad_step: f32,
    pub scale_step: f32,
}

impl Default for GizmoSnapSettings {
    fn default() -> Self {
        Self {
            enabled: false,
            translate_step: 0.25,
            rotate_rad_step: 15.0_f32.to_radians(),
            scale_step: 0.1,
        }
    }
}

impl GizmoSnapSettings {
    #[must_use]
    pub fn snap_scalar(val: f32, step: f32) -> f32 {
        if step <= 1e-6 {
            val
        } else {
            (val / step).round() * step
        }
    }

    #[must_use]
    pub fn snap_vec3_translation(&self, pos: Vec3) -> Vec3 {
        if !self.enabled {
            return pos;
        }
        Vec3::new(
            Self::snap_scalar(pos.x, self.translate_step),
            Self::snap_scalar(pos.y, self.translate_step),
            Self::snap_scalar(pos.z, self.translate_step),
        )
    }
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

    /// Intersects the ray with horizontal plane `y = plane_y`, returning the world hit point.
    #[must_use]
    pub fn intersect_horizontal_plane(self, plane_y: f32) -> Option<Vec3> {
        if self.direction.y.abs() < 1e-6 {
            return None;
        }
        let t = (plane_y - self.origin.y) / self.direction.y;
        if t >= 0.0 {
            Some(self.origin + self.direction * t)
        } else {
            None
        }
    }

    /// Computes `(ray_t, seg_u, closest_distance)` between this ray and finite 3D segment `[a, b]`.
    #[must_use]
    pub fn closest_approach_to_segment(self, a: Vec3, b: Vec3) -> (f32, f32, f32) {
        let u = self.direction;
        let v = b - a;
        let w = self.origin - a;
        let a_dot = u.dot(u).max(1e-8);
        let b_dot = u.dot(v);
        let c_dot = v.dot(v);
        let d_dot = u.dot(w);
        let e_dot = v.dot(w);
        let denom = a_dot * c_dot - b_dot * b_dot;

        let (ray_t, seg_s) = if c_dot < 1e-8 {
            ((-d_dot / a_dot).max(0.0), 0.0)
        } else if denom.abs() < 1e-7 {
            let s = (e_dot / c_dot).clamp(0.0, 1.0);
            (((b_dot * s - d_dot) / a_dot).max(0.0), s)
        } else {
            let s_unclamped = (a_dot * e_dot - b_dot * d_dot) / denom;
            let s = s_unclamped.clamp(0.0, 1.0);
            let t = ((b_dot * s - d_dot) / a_dot).max(0.0);
            let s_refined = ((b_dot * t + e_dot) / c_dot).clamp(0.0, 1.0);
            (t, s_refined)
        };

        let pt_ray = self.origin + u * ray_t;
        let pt_seg = a + v * seg_s;
        (ray_t, seg_s, (pt_ray - pt_seg).length())
    }
}

/// Ray-picks the closest [`GizmoAxis`] handle (`X`, `Y`, `Z` shafts or `XZ` ground quad) at `origin`.
#[must_use]
pub fn pick_gizmo_axis(
    ray: Ray3D,
    origin: Vec3,
    handle_length: f32,
    pick_tolerance: f32,
) -> GizmoAxis {
    let mut best = (GizmoAxis::None, pick_tolerance);
    let shafts = [
        (GizmoAxis::AxisX, origin + Vec3::X * handle_length),
        (GizmoAxis::AxisY, origin + Vec3::Y * handle_length),
        (GizmoAxis::AxisZ, origin + Vec3::Z * handle_length),
    ];
    for (axis, tip) in shafts {
        let (_, seg_u, dist) = ray.closest_approach_to_segment(origin, tip);
        if seg_u > 0.05 && dist < best.1 {
            best = (axis, dist);
        }
    }
    if best.0 != GizmoAxis::None {
        return best.0;
    }
    if let Some(hit_xz) = ray.intersect_horizontal_plane(origin.y) {
        let rel = hit_xz - origin;
        let pad = handle_length * 0.35;
        if rel.x >= 0.0 && rel.x <= pad && rel.z >= 0.0 && rel.z <= pad {
            return GizmoAxis::PlaneXZ;
        }
    }
    GizmoAxis::None
}

/// Projects two consecutive viewport rays onto `axis` anchored at `origin` to compute exact 3D drag delta.
#[must_use]
pub fn compute_axis_ray_drag_delta(
    prev_ray: Ray3D,
    curr_ray: Ray3D,
    origin: Vec3,
    axis: GizmoAxis,
) -> Vec3 {
    let axis_vec = match axis {
        GizmoAxis::None => return Vec3::ZERO,
        GizmoAxis::AxisX => Vec3::X,
        GizmoAxis::AxisY => Vec3::Y,
        GizmoAxis::AxisZ => Vec3::Z,
        GizmoAxis::PlaneXZ => {
            let (Some(p0), Some(p1)) = (
                prev_ray.intersect_horizontal_plane(origin.y),
                curr_ray.intersect_horizontal_plane(origin.y),
            ) else {
                return Vec3::ZERO;
            };
            return p1 - p0;
        }
    };
    let span = 1000.0_f32;
    let seg_a = origin - axis_vec * span;
    let seg_b = origin + axis_vec * span;
    let (_, u0, _) = prev_ray.closest_approach_to_segment(seg_a, seg_b);
    let (_, u1, _) = curr_ray.closest_approach_to_segment(seg_a, seg_b);
    axis_vec * ((u1 - u0) * (2.0 * span))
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

    /// Projects a world-space point into normalized screen UV `([0, 1]^2)` if in front of `z_near`.
    #[must_use]
    pub fn project_world_to_uv(&self, world_pos: Vec3, aspect_ratio: f32) -> Option<Vec2> {
        let rel = world_pos - self.eye;
        let depth = rel.dot(self.forward());
        if depth <= self.z_near {
            return None;
        }
        let half_h = (self.fov_y_rad * 0.5).tan() * depth;
        let half_w = half_h * aspect_ratio.max(1e-4);
        let ndc_x = rel.dot(self.right()) / half_w;
        let ndc_y = rel.dot(self.up()) / half_h;
        Some(Vec2::new(f32::midpoint(ndc_x, 1.0), (1.0 - ndc_y) * 0.5))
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
