//! 100% Safe Rust 16-byte-aligned 4-wide Structure-of-Arrays (`SoA`) SIMD primitives (`F32x4`,
//! `Vec3x4`, `Quatx4`) designed for guaranteed LLVM auto-vectorization (`SSE2`/`AVX2` `XMM` and
//! ARM `NEON` `float32x4_t`) under `#![forbid(unsafe_code)]`.

use std::ops::{Add, AddAssign, Div, Mul, Neg, Sub, SubAssign};

use crate::{Mat4, Quat, Vec3, Vec4};

/// 16-byte-aligned 4-lane `f32` SIMD register (`XMM` / `float32x4_t` layout).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct F32x4(pub [f32; 4]);

impl F32x4 {
    pub const ZERO: Self = Self([0.0; 4]);
    pub const ONE: Self = Self([1.0; 4]);

    #[inline]
    #[must_use]
    pub const fn new(a: f32, b: f32, c: f32, d: f32) -> Self {
        Self([a, b, c, d])
    }

    #[inline]
    #[must_use]
    pub const fn splat(v: f32) -> Self {
        Self([v, v, v, v])
    }

    #[inline]
    #[must_use]
    pub const fn to_array(self) -> [f32; 4] {
        self.0
    }

    /// Computes `(self * mul) + add` across all 4 lanes.
    ///
    /// Uses hardware FMA (`f32::mul_add`) only when `target_feature = "fma"` is enabled at
    /// compile time; otherwise falls back to `self * mul + add` so LLVM auto-vectorizes into
    /// packed `mulps` + `addps` instead of 4 sequential C-library `fmaf` calls.
    #[inline]
    #[must_use]
    pub fn mul_add(self, mul: Self, add: Self) -> Self {
        #[cfg(target_feature = "fma")]
        {
            Self([
                self.0[0].mul_add(mul.0[0], add.0[0]),
                self.0[1].mul_add(mul.0[1], add.0[1]),
                self.0[2].mul_add(mul.0[2], add.0[2]),
                self.0[3].mul_add(mul.0[3], add.0[3]),
            ])
        }
        #[cfg(not(target_feature = "fma"))]
        {
            Self([
                self.0[0] * mul.0[0] + add.0[0],
                self.0[1] * mul.0[1] + add.0[1],
                self.0[2] * mul.0[2] + add.0[2],
                self.0[3] * mul.0[3] + add.0[3],
            ])
        }
    }

    #[inline]
    #[must_use]
    pub fn abs(self) -> Self {
        Self([
            self.0[0].abs(),
            self.0[1].abs(),
            self.0[2].abs(),
            self.0[3].abs(),
        ])
    }

    #[inline]
    #[must_use]
    pub fn min(self, rhs: Self) -> Self {
        Self([
            self.0[0].min(rhs.0[0]),
            self.0[1].min(rhs.0[1]),
            self.0[2].min(rhs.0[2]),
            self.0[3].min(rhs.0[3]),
        ])
    }

    #[inline]
    #[must_use]
    pub fn max(self, rhs: Self) -> Self {
        Self([
            self.0[0].max(rhs.0[0]),
            self.0[1].max(rhs.0[1]),
            self.0[2].max(rhs.0[2]),
            self.0[3].max(rhs.0[3]),
        ])
    }

    #[inline]
    #[must_use]
    pub fn clamp(self, lo: Self, hi: Self) -> Self {
        self.max(lo).min(hi)
    }

    #[inline]
    #[must_use]
    pub fn sqrt(self) -> Self {
        Self([
            self.0[0].sqrt(),
            self.0[1].sqrt(),
            self.0[2].sqrt(),
            self.0[3].sqrt(),
        ])
    }

    #[inline]
    #[must_use]
    pub fn horizontal_sum(self) -> f32 {
        (self.0[0] + self.0[1]) + (self.0[2] + self.0[3])
    }

    /// Branchless lane-wise select: picks `if_neg` where `cond < 0.0`, else `if_non_neg`.
    #[inline]
    #[must_use]
    pub fn select_negative(cond: Self, if_neg: Self, if_non_neg: Self) -> Self {
        Self([
            if cond.0[0] < 0.0 {
                if_neg.0[0]
            } else {
                if_non_neg.0[0]
            },
            if cond.0[1] < 0.0 {
                if_neg.0[1]
            } else {
                if_non_neg.0[1]
            },
            if cond.0[2] < 0.0 {
                if_neg.0[2]
            } else {
                if_non_neg.0[2]
            },
            if cond.0[3] < 0.0 {
                if_neg.0[3]
            } else {
                if_non_neg.0[3]
            },
        ])
    }
}

impl Add for F32x4 {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self([
            self.0[0] + rhs.0[0],
            self.0[1] + rhs.0[1],
            self.0[2] + rhs.0[2],
            self.0[3] + rhs.0[3],
        ])
    }
}

impl AddAssign for F32x4 {
    #[inline]
    fn add_assign(&mut self, rhs: Self) {
        *self = *self + rhs;
    }
}

impl Sub for F32x4 {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self([
            self.0[0] - rhs.0[0],
            self.0[1] - rhs.0[1],
            self.0[2] - rhs.0[2],
            self.0[3] - rhs.0[3],
        ])
    }
}

impl SubAssign for F32x4 {
    #[inline]
    fn sub_assign(&mut self, rhs: Self) {
        *self = *self - rhs;
    }
}

impl Mul for F32x4 {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: Self) -> Self {
        Self([
            self.0[0] * rhs.0[0],
            self.0[1] * rhs.0[1],
            self.0[2] * rhs.0[2],
            self.0[3] * rhs.0[3],
        ])
    }
}

impl Mul<f32> for F32x4 {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: f32) -> Self {
        self * Self::splat(rhs)
    }
}

impl Div for F32x4 {
    type Output = Self;
    #[inline]
    fn div(self, rhs: Self) -> Self {
        Self([
            self.0[0] / rhs.0[0],
            self.0[1] / rhs.0[1],
            self.0[2] / rhs.0[2],
            self.0[3] / rhs.0[3],
        ])
    }
}

impl Neg for F32x4 {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        Self([-self.0[0], -self.0[1], -self.0[2], -self.0[3]])
    }
}

/// 4-wide Structure-of-Arrays (`SoA`) 3D vector batch (`x[4]`, `y[4]`, `z[4]`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Vec3x4 {
    pub x: F32x4,
    pub y: F32x4,
    pub z: F32x4,
}

impl Vec3x4 {
    pub const ZERO: Self = Self {
        x: F32x4::ZERO,
        y: F32x4::ZERO,
        z: F32x4::ZERO,
    };

    #[inline]
    #[must_use]
    pub const fn splat(v: Vec3) -> Self {
        Self {
            x: F32x4::splat(v.x),
            y: F32x4::splat(v.y),
            z: F32x4::splat(v.z),
        }
    }

    #[inline]
    #[must_use]
    pub const fn from_aos(v: [Vec3; 4]) -> Self {
        Self {
            x: F32x4::new(v[0].x, v[1].x, v[2].x, v[3].x),
            y: F32x4::new(v[0].y, v[1].y, v[2].y, v[3].y),
            z: F32x4::new(v[0].z, v[1].z, v[2].z, v[3].z),
        }
    }

    #[inline]
    #[must_use]
    pub const fn to_aos(self) -> [Vec3; 4] {
        [
            Vec3::new(self.x.0[0], self.y.0[0], self.z.0[0]),
            Vec3::new(self.x.0[1], self.y.0[1], self.z.0[1]),
            Vec3::new(self.x.0[2], self.y.0[2], self.z.0[2]),
            Vec3::new(self.x.0[3], self.y.0[3], self.z.0[3]),
        ]
    }

    #[inline]
    #[must_use]
    pub fn dot(self, rhs: Self) -> F32x4 {
        self.x.mul_add(rhs.x, self.y.mul_add(rhs.y, self.z * rhs.z))
    }

    #[inline]
    #[must_use]
    pub fn length_sq(self) -> F32x4 {
        self.dot(self)
    }

    #[inline]
    #[must_use]
    pub fn length(self) -> F32x4 {
        self.length_sq().sqrt()
    }

    #[inline]
    #[must_use]
    pub fn cross(self, rhs: Self) -> Self {
        Self {
            x: self.y * rhs.z - self.z * rhs.y,
            y: self.z * rhs.x - self.x * rhs.z,
            z: self.x * rhs.y - self.y * rhs.x,
        }
    }

    #[inline]
    #[must_use]
    pub fn normalize_or_zero(self) -> Self {
        let len = self.length();
        let inv = F32x4([
            if len.0[0] > 1e-6 { 1.0 / len.0[0] } else { 0.0 },
            if len.0[1] > 1e-6 { 1.0 / len.0[1] } else { 0.0 },
            if len.0[2] > 1e-6 { 1.0 / len.0[2] } else { 0.0 },
            if len.0[3] > 1e-6 { 1.0 / len.0[3] } else { 0.0 },
        ]);
        Self {
            x: self.x * inv,
            y: self.y * inv,
            z: self.z * inv,
        }
    }

    #[inline]
    #[must_use]
    pub fn lerp(self, rhs: Self, t: F32x4) -> Self {
        Self {
            x: (rhs.x - self.x).mul_add(t, self.x),
            y: (rhs.y - self.y).mul_add(t, self.y),
            z: (rhs.z - self.z).mul_add(t, self.z),
        }
    }

    /// Transforms 4 3D points (`w = 1.0`) simultaneously by affine `Mat4`.
    #[inline]
    #[must_use]
    pub fn transform_points_mat4(self, m: &Mat4) -> Self {
        let c0x = F32x4::splat(m.cols[0][0]);
        let c0y = F32x4::splat(m.cols[0][1]);
        let c0z = F32x4::splat(m.cols[0][2]);
        let c1x = F32x4::splat(m.cols[1][0]);
        let c1y = F32x4::splat(m.cols[1][1]);
        let c1z = F32x4::splat(m.cols[1][2]);
        let c2x = F32x4::splat(m.cols[2][0]);
        let c2y = F32x4::splat(m.cols[2][1]);
        let c2z = F32x4::splat(m.cols[2][2]);
        let tx = F32x4::splat(m.cols[3][0]);
        let ty = F32x4::splat(m.cols[3][1]);
        let tz = F32x4::splat(m.cols[3][2]);
        Self {
            x: c0x.mul_add(self.x, c1x.mul_add(self.y, c2x.mul_add(self.z, tx))),
            y: c0y.mul_add(self.x, c1y.mul_add(self.y, c2y.mul_add(self.z, ty))),
            z: c0z.mul_add(self.x, c1z.mul_add(self.y, c2z.mul_add(self.z, tz))),
        }
    }

    /// Tests 4 bounding spheres `(centers = self, radii)` against inward-pointing frustum `planes`
    /// (`dot(n, c) + d >= -r`), returning a 4-bit visibility bitmask (`bit i == 1` iff sphere `i` is inside).
    #[must_use]
    pub fn frustum_cull_spheres_mask(self, radii: F32x4, planes: &[Vec4]) -> u8 {
        let neg_r = -radii;
        let mut mask = 0x0Fu8;
        for p in planes {
            let dist = F32x4::splat(p.x).mul_add(
                self.x,
                F32x4::splat(p.y)
                    .mul_add(self.y, F32x4::splat(p.z).mul_add(self.z, F32x4::splat(p.w))),
            );
            let mut plane_mask = 0u8;
            if dist.0[0] >= neg_r.0[0] {
                plane_mask |= 1 << 0;
            }
            if dist.0[1] >= neg_r.0[1] {
                plane_mask |= 1 << 1;
            }
            if dist.0[2] >= neg_r.0[2] {
                plane_mask |= 1 << 2;
            }
            if dist.0[3] >= neg_r.0[3] {
                plane_mask |= 1 << 3;
            }
            mask &= plane_mask;
            if mask == 0 {
                return 0;
            }
        }
        mask
    }
}

impl Add for Vec3x4 {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self {
            x: self.x + rhs.x,
            y: self.y + rhs.y,
            z: self.z + rhs.z,
        }
    }
}

impl Sub for Vec3x4 {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self {
            x: self.x - rhs.x,
            y: self.y - rhs.y,
            z: self.z - rhs.z,
        }
    }
}

impl Mul<F32x4> for Vec3x4 {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: F32x4) -> Self {
        Self {
            x: self.x * rhs,
            y: self.y * rhs,
            z: self.z * rhs,
        }
    }
}

/// 4-wide Structure-of-Arrays (`SoA`) unit quaternion batch for vectorized pose blending and rotation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Quatx4 {
    pub x: F32x4,
    pub y: F32x4,
    pub z: F32x4,
    pub w: F32x4,
}

impl Default for Quatx4 {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl Quatx4 {
    pub const IDENTITY: Self = Self {
        x: F32x4::ZERO,
        y: F32x4::ZERO,
        z: F32x4::ZERO,
        w: F32x4::ONE,
    };

    #[inline]
    #[must_use]
    pub const fn from_aos(q: [Quat; 4]) -> Self {
        Self {
            x: F32x4::new(q[0].x, q[1].x, q[2].x, q[3].x),
            y: F32x4::new(q[0].y, q[1].y, q[2].y, q[3].y),
            z: F32x4::new(q[0].z, q[1].z, q[2].z, q[3].z),
            w: F32x4::new(q[0].w, q[1].w, q[2].w, q[3].w),
        }
    }

    #[inline]
    #[must_use]
    pub const fn to_aos(self) -> [Quat; 4] {
        [
            Quat::new(self.x.0[0], self.y.0[0], self.z.0[0], self.w.0[0]),
            Quat::new(self.x.0[1], self.y.0[1], self.z.0[1], self.w.0[1]),
            Quat::new(self.x.0[2], self.y.0[2], self.z.0[2], self.w.0[2]),
            Quat::new(self.x.0[3], self.y.0[3], self.z.0[3], self.w.0[3]),
        ]
    }

    #[inline]
    #[must_use]
    pub fn dot(self, rhs: Self) -> F32x4 {
        self.x.mul_add(
            rhs.x,
            self.y.mul_add(rhs.y, self.z.mul_add(rhs.z, self.w * rhs.w)),
        )
    }

    #[inline]
    #[must_use]
    pub fn normalize(self) -> Self {
        let len = self.dot(self).sqrt();
        let mut rx = [0.0f32; 4];
        let mut ry = [0.0f32; 4];
        let mut rz = [0.0f32; 4];
        let mut rw = [1.0f32; 4];
        for i in 0..4 {
            let l = len.0[i];
            if l.is_finite() && l > 1e-6 {
                let inv = 1.0 / l;
                rx[i] = self.x.0[i] * inv;
                ry[i] = self.y.0[i] * inv;
                rz[i] = self.z.0[i] * inv;
                rw[i] = self.w.0[i] * inv;
            }
        }
        Self {
            x: F32x4(rx),
            y: F32x4(ry),
            z: F32x4(rz),
            w: F32x4(rw),
        }
    }

    /// Branchless shortest-arc normalized quaternion interpolation across 4 joints simultaneously.
    #[inline]
    #[must_use]
    pub fn nlerp_shortest(self, rhs: Self, t: F32x4) -> Self {
        let d = self.dot(rhs);
        let rx = F32x4::select_negative(d, -rhs.x, rhs.x);
        let ry = F32x4::select_negative(d, -rhs.y, rhs.y);
        let rz = F32x4::select_negative(d, -rhs.z, rhs.z);
        let rw = F32x4::select_negative(d, -rhs.w, rhs.w);
        Self {
            x: (rx - self.x).mul_add(t, self.x),
            y: (ry - self.y).mul_add(t, self.y),
            z: (rz - self.z).mul_add(t, self.z),
            w: (rw - self.w).mul_add(t, self.w),
        }
        .normalize()
    }

    /// Rotates 4 3D vectors simultaneously (`v' = v + 2*w*(q_xyz × v) + 2*(q_xyz × (q_xyz × v))`).
    #[inline]
    #[must_use]
    pub fn rotate_vec3(self, v: Vec3x4) -> Vec3x4 {
        let qv = Vec3x4 {
            x: self.x,
            y: self.y,
            z: self.z,
        };
        let t = qv.cross(v) * F32x4::splat(2.0);
        v + (t * self.w) + qv.cross(t)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f32x4_mul_add_accuracy_and_bit_determinism() {
        let a = F32x4::new(-3.25, 0.125, 7.5, -0.000_976_562_5);
        let b = F32x4::new(2.75, -4.5, 0.333_333_34, 16.0);
        let c = F32x4::new(1.125, 9.0, -2.5, 0.5);

        let r1 = a.mul_add(b, c);
        let r2 = a.mul_add(b, c);
        for lane in 0..4 {
            assert_eq!(r1.0[lane].to_bits(), r2.0[lane].to_bits());
            let expected_f64 = f64::from(a.0[lane]) * f64::from(b.0[lane]) + f64::from(c.0[lane]);
            let err = (f64::from(r1.0[lane]) - expected_f64).abs();
            assert!(
                err <= 1e-6 * expected_f64.abs().max(1.0),
                "lane {lane} error {err} exceeded tolerance"
            );
        }

        // Verify lane permutation invariance (lane i does not depend on neighboring lanes).
        let a_rev = F32x4::new(a.0[3], a.0[2], a.0[1], a.0[0]);
        let b_rev = F32x4::new(b.0[3], b.0[2], b.0[1], b.0[0]);
        let c_rev = F32x4::new(c.0[3], c.0[2], c.0[1], c.0[0]);
        let r_rev = a_rev.mul_add(b_rev, c_rev);
        for lane in 0..4 {
            assert_eq!(r1.0[lane].to_bits(), r_rev.0[3 - lane].to_bits());
        }
    }
}
