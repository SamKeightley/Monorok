#![forbid(unsafe_code)]
//! `monorok-math`: Zero-dependency right-handed Y-up 2D/3D linear algebra (`Vec2`, `Vec3`,
//! `Vec4`, `Quat`, `Mat4` with reverse-Z infinite projection), 2D/3D spatial geometry (`Rect`,
//! `Circle`, `ViewportRay`, `Camera2D`, `CameraRig3D`, `Color`, `Ease`), 64-bit sector world
//! coordinates (`WorldPos64`), and `Q16.16` integer lockstep math (`Fix32`, `FixVec2`).

pub mod fixed_math;
pub mod simd4;
pub mod simd8;
pub mod spatial2d;
pub mod world_pos;

pub use fixed_math::{Fix32, FixVec2};
pub use simd4::{F32x4, Quatx4, Vec3x4};
pub use simd8::{F32x8, Vec3x8};
pub use spatial2d::{
    point_in_triangle_2d, segment_intersection_2d, world_to_screen_px, Camera2D, CameraRig3D,
    CameraRigMode3D, Circle, Color, Ease, Rect, ViewportRay,
};
pub use world_pos::{det_cos, det_sin, WorldPos64};

use std::ops::{Add, AddAssign, Div, Mul, MulAssign, Neg, Sub, SubAssign};

/// 2D floating-point vector (`UV` coordinates, screen space, 2D sprites).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Vec2 {
    pub x: f32,
    pub y: f32,
}

impl Vec2 {
    pub const ZERO: Self = Self::new(0.0, 0.0);
    pub const ONE: Self = Self::new(1.0, 1.0);

    #[must_use]
    pub const fn new(x: f32, y: f32) -> Self {
        Self { x, y }
    }

    #[must_use]
    pub const fn splat(v: f32) -> Self {
        Self { x: v, y: v }
    }

    #[must_use]
    pub fn dot(self, rhs: Self) -> f32 {
        self.x * rhs.x + self.y * rhs.y
    }

    #[must_use]
    pub fn length_sq(self) -> f32 {
        self.dot(self)
    }

    #[must_use]
    pub fn length(self) -> f32 {
        self.length_sq().sqrt()
    }

    #[must_use]
    pub fn normalize_or_zero(self) -> Self {
        let len = self.length();
        if len > 1e-6 {
            self / len
        } else {
            Self::ZERO
        }
    }

    #[must_use]
    pub fn lerp(self, rhs: Self, t: f32) -> Self {
        self + (rhs - self) * t
    }
}

impl Add for Vec2 {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        Self::new(self.x + rhs.x, self.y + rhs.y)
    }
}

impl Sub for Vec2 {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        Self::new(self.x - rhs.x, self.y - rhs.y)
    }
}

impl Mul<f32> for Vec2 {
    type Output = Self;
    fn mul(self, rhs: f32) -> Self {
        Self::new(self.x * rhs, self.y * rhs)
    }
}

impl Div<f32> for Vec2 {
    type Output = Self;
    fn div(self, rhs: f32) -> Self {
        Self::new(self.x / rhs, self.y / rhs)
    }
}

impl AddAssign for Vec2 {
    fn add_assign(&mut self, rhs: Self) {
        self.x += rhs.x;
        self.y += rhs.y;
    }
}

impl SubAssign for Vec2 {
    fn sub_assign(&mut self, rhs: Self) {
        self.x -= rhs.x;
        self.y -= rhs.y;
    }
}

impl MulAssign<f32> for Vec2 {
    fn mul_assign(&mut self, rhs: f32) {
        self.x *= rhs;
        self.y *= rhs;
    }
}

impl Neg for Vec2 {
    type Output = Self;
    fn neg(self) -> Self {
        Self::new(-self.x, -self.y)
    }
}

/// 3D vector in right-handed Y-up space (`+X` right, `+Y` up, `-Z` forward).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Vec3 {
    pub x: f32,
    pub y: f32,
    pub z: f32,
}

impl Vec3 {
    pub const ZERO: Self = Self::new(0.0, 0.0, 0.0);
    pub const ONE: Self = Self::new(1.0, 1.0, 1.0);
    pub const X: Self = Self::new(1.0, 0.0, 0.0);
    pub const Y: Self = Self::new(0.0, 1.0, 0.0);
    pub const Z: Self = Self::new(0.0, 0.0, 1.0);
    pub const NEG_X: Self = Self::new(-1.0, 0.0, 0.0);
    pub const NEG_Y: Self = Self::new(0.0, -1.0, 0.0);
    pub const NEG_Z: Self = Self::new(0.0, 0.0, -1.0);

    #[must_use]
    pub const fn new(x: f32, y: f32, z: f32) -> Self {
        Self { x, y, z }
    }

    #[must_use]
    pub fn abs(self) -> Self {
        Self::new(self.x.abs(), self.y.abs(), self.z.abs())
    }

    #[must_use]
    pub const fn splat(v: f32) -> Self {
        Self::new(v, v, v)
    }

    #[must_use]
    pub fn scale(self, s: f32) -> Self {
        self * s
    }

    #[must_use]
    pub fn dot(self, rhs: Self) -> f32 {
        self.x * rhs.x + self.y * rhs.y + self.z * rhs.z
    }

    #[must_use]
    pub fn cross(self, rhs: Self) -> Self {
        Self::new(
            self.y * rhs.z - self.z * rhs.y,
            self.z * rhs.x - self.x * rhs.z,
            self.x * rhs.y - self.y * rhs.x,
        )
    }

    #[must_use]
    pub fn component_mul(self, rhs: Self) -> Self {
        Self::new(self.x * rhs.x, self.y * rhs.y, self.z * rhs.z)
    }

    #[must_use]
    pub fn min(self, rhs: Self) -> Self {
        Self::new(self.x.min(rhs.x), self.y.min(rhs.y), self.z.min(rhs.z))
    }

    #[must_use]
    pub fn max(self, rhs: Self) -> Self {
        Self::new(self.x.max(rhs.x), self.y.max(rhs.y), self.z.max(rhs.z))
    }

    #[must_use]
    pub fn length_sq(self) -> f32 {
        self.dot(self)
    }

    #[must_use]
    pub fn length(self) -> f32 {
        self.length_sq().sqrt()
    }

    #[must_use]
    pub fn distance(self, other: Self) -> f32 {
        (self - other).length()
    }

    #[must_use]
    pub fn normalize_or_zero(self) -> Self {
        let len = self.length();
        if len > 1e-6 {
            self / len
        } else {
            Self::ZERO
        }
    }

    #[must_use]
    pub fn lerp(self, rhs: Self, t: f32) -> Self {
        self + (rhs - self) * t
    }
}

impl Add for Vec3 {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        Self::new(self.x + rhs.x, self.y + rhs.y, self.z + rhs.z)
    }
}

impl AddAssign for Vec3 {
    fn add_assign(&mut self, rhs: Self) {
        *self = *self + rhs;
    }
}

impl Sub for Vec3 {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        Self::new(self.x - rhs.x, self.y - rhs.y, self.z - rhs.z)
    }
}

impl SubAssign for Vec3 {
    fn sub_assign(&mut self, rhs: Self) {
        *self = *self - rhs;
    }
}

impl Mul<f32> for Vec3 {
    type Output = Self;
    fn mul(self, rhs: f32) -> Self {
        Self::new(self.x * rhs, self.y * rhs, self.z * rhs)
    }
}

impl MulAssign<f32> for Vec3 {
    fn mul_assign(&mut self, rhs: f32) {
        *self = *self * rhs;
    }
}

impl Div<f32> for Vec3 {
    type Output = Self;
    fn div(self, rhs: f32) -> Self {
        Self::new(self.x / rhs, self.y / rhs, self.z / rhs)
    }
}

impl Neg for Vec3 {
    type Output = Self;
    fn neg(self) -> Self {
        Self::new(-self.x, -self.y, -self.z)
    }
}

/// 4D homogeneous vector (`#[repr(C)]`, 16-byte GPU buffer compatible).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Vec4 {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub w: f32,
}

impl Vec4 {
    pub const ZERO: Self = Self::new(0.0, 0.0, 0.0, 0.0);

    #[must_use]
    pub const fn new(x: f32, y: f32, z: f32, w: f32) -> Self {
        Self { x, y, z, w }
    }

    #[must_use]
    pub const fn from_vec3(v: Vec3, w: f32) -> Self {
        Self::new(v.x, v.y, v.z, w)
    }

    #[must_use]
    pub fn dot(self, rhs: Self) -> f32 {
        self.x * rhs.x + self.y * rhs.y + self.z * rhs.z + self.w * rhs.w
    }
}

/// Unit quaternion representing 3D orientation (`x, y, z` vector part, `w` scalar part).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Quat {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub w: f32,
}

impl Default for Quat {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl Quat {
    pub const IDENTITY: Self = Self::new(0.0, 0.0, 0.0, 1.0);

    #[must_use]
    pub const fn new(x: f32, y: f32, z: f32, w: f32) -> Self {
        Self { x, y, z, w }
    }

    #[must_use]
    pub fn from_axis_angle(axis: Vec3, angle_rad: f32) -> Self {
        let norm_axis = axis.normalize_or_zero();
        if norm_axis == Vec3::ZERO {
            return Self::IDENTITY;
        }
        let half = angle_rad * 0.5;
        let s = half.sin();
        Self::new(
            norm_axis.x * s,
            norm_axis.y * s,
            norm_axis.z * s,
            half.cos(),
        )
        .normalize()
    }

    #[must_use]
    pub fn from_rotation_y(angle_rad: f32) -> Self {
        let half = angle_rad * 0.5;
        Self::new(0.0, half.sin(), 0.0, half.cos())
    }

    #[must_use]
    pub fn dot(self, rhs: Self) -> f32 {
        self.x * rhs.x + self.y * rhs.y + self.z * rhs.z + self.w * rhs.w
    }

    #[must_use]
    pub fn normalize(self) -> Self {
        let len = self.dot(self).sqrt();
        if len > 1e-6 {
            Self::new(self.x / len, self.y / len, self.z / len, self.w / len)
        } else {
            Self::IDENTITY
        }
    }

    #[must_use]
    pub const fn conjugate(self) -> Self {
        Self::new(-self.x, -self.y, -self.z, self.w)
    }

    /// Spherical linear interpolation along the shortest arc.
    #[must_use]
    pub fn slerp(self, mut end: Self, t: f32) -> Self {
        let clamped_t = t.clamp(0.0, 1.0);
        let mut cos_theta = self.dot(end);
        if cos_theta < 0.0 {
            end = Self::new(-end.x, -end.y, -end.z, -end.w);
            cos_theta = -cos_theta;
        }
        if cos_theta > 0.9995 {
            return Self::new(
                self.x + (end.x - self.x) * clamped_t,
                self.y + (end.y - self.y) * clamped_t,
                self.z + (end.z - self.z) * clamped_t,
                self.w + (end.w - self.w) * clamped_t,
            )
            .normalize();
        }
        let theta = cos_theta.clamp(-1.0, 1.0).acos();
        let sin_theta = theta.sin();
        let wa = ((1.0 - clamped_t) * theta).sin() / sin_theta;
        let wb = (clamped_t * theta).sin() / sin_theta;
        Self::new(
            self.x * wa + end.x * wb,
            self.y * wa + end.y * wb,
            self.z * wa + end.z * wb,
            self.w * wa + end.w * wb,
        )
        .normalize()
    }
}

impl Mul<Quat> for Quat {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self {
        Self::new(
            self.w * rhs.x + self.x * rhs.w + self.y * rhs.z - self.z * rhs.y,
            self.w * rhs.y - self.x * rhs.z + self.y * rhs.w + self.z * rhs.x,
            self.w * rhs.z + self.x * rhs.y - self.y * rhs.x + self.z * rhs.w,
            self.w * rhs.w - self.x * rhs.x - self.y * rhs.y - self.z * rhs.z,
        )
    }
}

impl Mul<Vec3> for Quat {
    type Output = Vec3;
    fn mul(self, v: Vec3) -> Vec3 {
        let u = Vec3::new(self.x, self.y, self.z);
        let t = u.cross(v) * 2.0;
        v + t * self.w + u.cross(t)
    }
}

/// Column-major 4x4 homogeneous matrix matching Slang / HLSL / SPIR-V column layout (`MATH-001`, `REN-005`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Mat4 {
    pub cols: [[f32; 4]; 4],
}

impl Default for Mat4 {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl Mat4 {
    pub const IDENTITY: Self = Self {
        cols: [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
    };

    #[must_use]
    pub fn from_scale_rotation_translation(scale: Vec3, rotation: Quat, translation: Vec3) -> Self {
        let q = rotation.normalize();
        let x2 = q.x + q.x;
        let y2 = q.y + q.y;
        let z2 = q.z + q.z;
        let xx = q.x * x2;
        let xy = q.x * y2;
        let xz = q.x * z2;
        let yy = q.y * y2;
        let yz = q.y * z2;
        let zz = q.z * z2;
        let wx = q.w * x2;
        let wy = q.w * y2;
        let wz = q.w * z2;

        Self {
            cols: [
                [
                    (1.0 - (yy + zz)) * scale.x,
                    (xy + wz) * scale.x,
                    (xz - wy) * scale.x,
                    0.0,
                ],
                [
                    (xy - wz) * scale.y,
                    (1.0 - (xx + zz)) * scale.y,
                    (yz + wx) * scale.y,
                    0.0,
                ],
                [
                    (xz + wy) * scale.z,
                    (yz - wx) * scale.z,
                    (1.0 - (xx + yy)) * scale.z,
                    0.0,
                ],
                [translation.x, translation.y, translation.z, 1.0],
            ],
        }
    }

    /// Right-handed view matrix looking from `eye` toward `target` with `up` (`MATH-002`).
    #[must_use]
    pub fn look_at_rh(eye: Vec3, target: Vec3, up: Vec3) -> Self {
        let f = (target - eye).normalize_or_zero();
        let s = f.cross(up).normalize_or_zero();
        let u = s.cross(f);

        Self {
            cols: [
                [s.x, u.x, -f.x, 0.0],
                [s.y, u.y, -f.y, 0.0],
                [s.z, u.z, -f.z, 0.0],
                [-s.dot(eye), -u.dot(eye), f.dot(eye), 1.0],
            ],
        }
    }

    /// Right-handed Reverse-Z perspective matrix with an infinite far plane (`REN-005`).
    #[must_use]
    pub fn perspective_infinite_reverse_z_rh(
        fov_y_radians: f32,
        aspect_ratio: f32,
        z_near: f32,
    ) -> Self {
        let f = 1.0 / (fov_y_radians * 0.5).tan();
        Self {
            cols: [
                [f / aspect_ratio.max(1e-4), 0.0, 0.0, 0.0],
                [0.0, f, 0.0, 0.0],
                [0.0, 0.0, 0.0, -1.0],
                [0.0, 0.0, z_near, 0.0],
            ],
        }
    }

    #[must_use]
    pub fn transform_point3(&self, p: Vec3) -> Vec3 {
        let c0 = self.cols[0];
        let c1 = self.cols[1];
        let c2 = self.cols[2];
        let c3 = self.cols[3];
        Vec3::new(
            c0[0] * p.x + c1[0] * p.y + c2[0] * p.z + c3[0],
            c0[1] * p.x + c1[1] * p.y + c2[1] * p.z + c3[1],
            c0[2] * p.x + c1[2] * p.y + c2[2] * p.z + c3[2],
        )
    }

    #[must_use]
    pub fn mul_vec4(&self, v: Vec4) -> Vec4 {
        let c0 = self.cols[0];
        let c1 = self.cols[1];
        let c2 = self.cols[2];
        let c3 = self.cols[3];
        Vec4::new(
            c0[0] * v.x + c1[0] * v.y + c2[0] * v.z + c3[0] * v.w,
            c0[1] * v.x + c1[1] * v.y + c2[1] * v.z + c3[1] * v.w,
            c0[2] * v.x + c1[2] * v.y + c2[2] * v.z + c3[2] * v.w,
            c0[3] * v.x + c1[3] * v.y + c2[3] * v.z + c3[3] * v.w,
        )
    }
}

impl Mul<Mat4> for Mat4 {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self {
        let mut out = [[0.0f32; 4]; 4];
        for (col_idx, rhs_col) in rhs.cols.iter().enumerate() {
            let v = self.mul_vec4(Vec4::new(rhs_col[0], rhs_col[1], rhs_col[2], rhs_col[3]));
            out[col_idx] = [v.x, v.y, v.z, v.w];
        }
        Self { cols: out }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn math_vectors_quats_reverse_z_fix32_worldpos64_and_camera_rigs_work() {
        let v2 = Vec2::new(3.0, 4.0);
        assert!((v2.length() - 5.0).abs() < 1e-5);
        assert!((v2.normalize_or_zero().length() - 1.0).abs() < 1e-5);

        // Right-handed basis: +X cross +Y = +Z.
        assert_eq!(Vec3::X.cross(Vec3::Y), Vec3::Z);
        let q90 = Quat::from_rotation_y(std::f32::consts::FRAC_PI_2);
        let rot_z = q90 * Vec3::Z;
        assert!((rot_z.x - 1.0).abs() < 1e-5 && rot_z.z.abs() < 1e-5);
        let q_mid = Quat::IDENTITY.slerp(q90, 0.5);
        assert!((q_mid.dot(q_mid) - 1.0).abs() < 1e-5);

        // Reverse-Z infinite perspective maps `z = -z_near` -> NDC `z = 1.0`, `z -> -inf` -> `0.0`.
        let proj = Mat4::perspective_infinite_reverse_z_rh(1.0, 16.0 / 9.0, 0.1);
        let near_clip = proj.mul_vec4(Vec4::new(0.0, 0.0, -0.1, 1.0));
        assert!(((near_clip.z / near_clip.w) - 1.0).abs() < 1e-5);
        let far_clip = proj.mul_vec4(Vec4::new(0.0, 0.0, -10_000.0, 1.0));
        assert!((far_clip.z / far_clip.w) > 0.0 && (far_clip.z / far_clip.w) < 1e-3);

        // Deterministic Q16.16 `Fix32` / `FixVec2` lockstep integer math.
        let fx = FixVec2::new(Fix32::from_int(6), Fix32::from_int(8));
        assert_eq!(fx.length().to_f32().round() as i32, 10);

        // `WorldPos64` sub-millimetre precision at `1,000 km` (`1,000,000 m`).
        let cam_p = WorldPos64::from_f64(1_000_000.0, 12.0, -500_000.0);
        let obj_p = WorldPos64::from_f64(1_000_001.25, 12.5, -499_999.5);
        let rel = obj_p.relative_to(cam_p);
        assert!(
            (rel.x - 1.25).abs() < 1e-4 && (rel.y - 0.5).abs() < 1e-4 && (rel.z - 0.5).abs() < 1e-4
        );

        // 5-mode `CameraRig3D` evaluation (`Orbit`, `FreeFly`, `FirstPerson`, `ThirdPerson`, `RtsPanZoom`).
        let mut rig = CameraRig3D::orbit(Vec3::ZERO, 8.0, 0.2, 0.4);
        rig.rotate_mouse((12.0, -6.0));
        rig.zoom_wheel(1.5, 2.0, 40.0);
        let (eye0, tgt0) = rig.eye_and_target();
        assert!((eye0 - tgt0).length() > 1.0);
        let mut rts = CameraRig3D::rts_pan_zoom(Vec3::ZERO, 12.0, -0.8);
        rts.step(Vec2::new(1.0, -1.0), 0.0, 0.1);
        let (eye1, _) = rts.eye_and_target();
        assert!(eye1.y > 1.0);

        // 4-wide SoA `F32x4`, `Vec3x4`, and `Quatx4` SIMD parity against scalar math.
        let pts = [
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 2.0, 0.0),
            Vec3::new(0.0, 0.0, 3.0),
            Vec3::new(-4.0, 1.0, 2.0),
        ];
        let xform =
            Mat4::from_scale_rotation_translation(Vec3::splat(2.0), q90, Vec3::new(3.0, -1.0, 5.0));
        let simd_out = Vec3x4::from_aos(pts).transform_points_mat4(&xform).to_aos();
        for idx in 0..4 {
            let p4 = xform.mul_vec4(Vec4::new(pts[idx].x, pts[idx].y, pts[idx].z, 1.0));
            assert!((simd_out[idx] - Vec3::new(p4.x, p4.y, p4.z)).length() < 1e-4);
        }
        let planes = [Vec4::new(1.0, 0.0, 0.0, 2.0)]; // x >= -2.0
        let vis = Vec3x4::from_aos(pts).frustum_cull_spheres_mask(F32x4::splat(0.5), &planes);
        assert_eq!(vis, 0b0111); // lane 3 (`x = -4.0`, `r = 0.5`) is culled!
        let rot4 = Quatx4::from_aos([q90; 4])
            .rotate_vec3(Vec3x4::splat(Vec3::Z))
            .to_aos();
        assert!((rot4[0].x - 1.0).abs() < 1e-5 && rot4[3].z.abs() < 1e-5);
    }
}
