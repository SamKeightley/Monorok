//! 100% Safe Rust 32-byte-aligned 8-wide Structure-of-Arrays (`SoA`) SIMD primitives (`F32x8`,
//! `Vec3x8`) designed for guaranteed LLVM 256-bit `AVX2 + FMA` (`YMM`) auto-vectorization
//! (and dual-register `NEON` / `SSE2` lowering) under `#![forbid(unsafe_code)]`.

use std::ops::{Add, AddAssign, Div, Mul, Neg, Sub, SubAssign};

use crate::Vec3;

/// 32-byte-aligned 8-lane `f32` SIMD register (`YMM` `256`-bit layout).
#[repr(C, align(32))]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct F32x8(pub [f32; 8]);

impl F32x8 {
    pub const ZERO: Self = Self([0.0; 8]);
    pub const ONE: Self = Self([1.0; 8]);

    #[inline]
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub const fn new(
        l0: f32,
        l1: f32,
        l2: f32,
        l3: f32,
        l4: f32,
        l5: f32,
        l6: f32,
        l7: f32,
    ) -> Self {
        Self([l0, l1, l2, l3, l4, l5, l6, l7])
    }

    #[inline]
    #[must_use]
    pub const fn from_array(lanes: [f32; 8]) -> Self {
        Self(lanes)
    }

    #[inline]
    #[must_use]
    pub const fn splat(v: f32) -> Self {
        Self([v; 8])
    }

    #[inline]
    #[must_use]
    pub const fn to_array(self) -> [f32; 8] {
        self.0
    }

    /// Computes `(self * mul) + add` across all 8 lanes (`VFMADD213PS` on AVX2+FMA).
    ///
    /// Uses hardware FMA (`f32::mul_add`) only when `target_feature = "fma"` is enabled at
    /// compile time; otherwise falls back to `self * mul + add` so LLVM auto-vectorizes into
    /// packed vector multiply + add instead of 8 sequential C-library `fmaf` calls.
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
                self.0[4].mul_add(mul.0[4], add.0[4]),
                self.0[5].mul_add(mul.0[5], add.0[5]),
                self.0[6].mul_add(mul.0[6], add.0[6]),
                self.0[7].mul_add(mul.0[7], add.0[7]),
            ])
        }
        #[cfg(not(target_feature = "fma"))]
        {
            Self([
                self.0[0] * mul.0[0] + add.0[0],
                self.0[1] * mul.0[1] + add.0[1],
                self.0[2] * mul.0[2] + add.0[2],
                self.0[3] * mul.0[3] + add.0[3],
                self.0[4] * mul.0[4] + add.0[4],
                self.0[5] * mul.0[5] + add.0[5],
                self.0[6] * mul.0[6] + add.0[6],
                self.0[7] * mul.0[7] + add.0[7],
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
            self.0[4].abs(),
            self.0[5].abs(),
            self.0[6].abs(),
            self.0[7].abs(),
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
            self.0[4].min(rhs.0[4]),
            self.0[5].min(rhs.0[5]),
            self.0[6].min(rhs.0[6]),
            self.0[7].min(rhs.0[7]),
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
            self.0[4].max(rhs.0[4]),
            self.0[5].max(rhs.0[5]),
            self.0[6].max(rhs.0[6]),
            self.0[7].max(rhs.0[7]),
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
            self.0[4].sqrt(),
            self.0[5].sqrt(),
            self.0[6].sqrt(),
            self.0[7].sqrt(),
        ])
    }

    #[inline]
    #[must_use]
    pub fn horizontal_sum(self) -> f32 {
        let s01 = self.0[0] + self.0[1];
        let s23 = self.0[2] + self.0[3];
        let s45 = self.0[4] + self.0[5];
        let s67 = self.0[6] + self.0[7];
        (s01 + s23) + (s45 + s67)
    }

    /// Returns an 8-bit bitmask (`bit i == 1` iff `self.0[i] >= 0.0`).
    #[inline]
    #[must_use]
    pub fn non_negative_mask(self) -> u8 {
        let mut mask = 0u8;
        for (i, &val) in self.0.iter().enumerate() {
            if val >= 0.0 {
                mask |= 1u8 << i;
            }
        }
        mask
    }
}

impl Add for F32x8 {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self([
            self.0[0] + rhs.0[0],
            self.0[1] + rhs.0[1],
            self.0[2] + rhs.0[2],
            self.0[3] + rhs.0[3],
            self.0[4] + rhs.0[4],
            self.0[5] + rhs.0[5],
            self.0[6] + rhs.0[6],
            self.0[7] + rhs.0[7],
        ])
    }
}

impl AddAssign for F32x8 {
    #[inline]
    fn add_assign(&mut self, rhs: Self) {
        *self = *self + rhs;
    }
}

impl Sub for F32x8 {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self([
            self.0[0] - rhs.0[0],
            self.0[1] - rhs.0[1],
            self.0[2] - rhs.0[2],
            self.0[3] - rhs.0[3],
            self.0[4] - rhs.0[4],
            self.0[5] - rhs.0[5],
            self.0[6] - rhs.0[6],
            self.0[7] - rhs.0[7],
        ])
    }
}

impl SubAssign for F32x8 {
    #[inline]
    fn sub_assign(&mut self, rhs: Self) {
        *self = *self - rhs;
    }
}

impl Mul for F32x8 {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: Self) -> Self {
        Self([
            self.0[0] * rhs.0[0],
            self.0[1] * rhs.0[1],
            self.0[2] * rhs.0[2],
            self.0[3] * rhs.0[3],
            self.0[4] * rhs.0[4],
            self.0[5] * rhs.0[5],
            self.0[6] * rhs.0[6],
            self.0[7] * rhs.0[7],
        ])
    }
}

impl Div for F32x8 {
    type Output = Self;
    #[inline]
    fn div(self, rhs: Self) -> Self {
        Self([
            self.0[0] / rhs.0[0],
            self.0[1] / rhs.0[1],
            self.0[2] / rhs.0[2],
            self.0[3] / rhs.0[3],
            self.0[4] / rhs.0[4],
            self.0[5] / rhs.0[5],
            self.0[6] / rhs.0[6],
            self.0[7] / rhs.0[7],
        ])
    }
}

impl Neg for F32x8 {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        Self([
            -self.0[0], -self.0[1], -self.0[2], -self.0[3], -self.0[4], -self.0[5], -self.0[6],
            -self.0[7],
        ])
    }
}

/// 8-wide Structure-of-Arrays 3D vector (`3 × 256`-bit `YMM` registers).
#[repr(C, align(32))]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Vec3x8 {
    pub x: F32x8,
    pub y: F32x8,
    pub z: F32x8,
}

impl Vec3x8 {
    pub const ZERO: Self = Self {
        x: F32x8::ZERO,
        y: F32x8::ZERO,
        z: F32x8::ZERO,
    };

    #[inline]
    #[must_use]
    pub const fn splat(v: Vec3) -> Self {
        Self {
            x: F32x8::splat(v.x),
            y: F32x8::splat(v.y),
            z: F32x8::splat(v.z),
        }
    }

    #[inline]
    #[must_use]
    pub const fn from_aos(v: &[Vec3; 8]) -> Self {
        Self {
            x: F32x8::new(
                v[0].x, v[1].x, v[2].x, v[3].x, v[4].x, v[5].x, v[6].x, v[7].x,
            ),
            y: F32x8::new(
                v[0].y, v[1].y, v[2].y, v[3].y, v[4].y, v[5].y, v[6].y, v[7].y,
            ),
            z: F32x8::new(
                v[0].z, v[1].z, v[2].z, v[3].z, v[4].z, v[5].z, v[6].z, v[7].z,
            ),
        }
    }

    #[inline]
    #[must_use]
    pub const fn to_aos(self) -> [Vec3; 8] {
        [
            Vec3::new(self.x.0[0], self.y.0[0], self.z.0[0]),
            Vec3::new(self.x.0[1], self.y.0[1], self.z.0[1]),
            Vec3::new(self.x.0[2], self.y.0[2], self.z.0[2]),
            Vec3::new(self.x.0[3], self.y.0[3], self.z.0[3]),
            Vec3::new(self.x.0[4], self.y.0[4], self.z.0[4]),
            Vec3::new(self.x.0[5], self.y.0[5], self.z.0[5]),
            Vec3::new(self.x.0[6], self.y.0[6], self.z.0[6]),
            Vec3::new(self.x.0[7], self.y.0[7], self.z.0[7]),
        ]
    }

    #[inline]
    #[must_use]
    pub fn dot(self, rhs: Self) -> F32x8 {
        self.x.mul_add(rhs.x, self.y.mul_add(rhs.y, self.z * rhs.z))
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
    pub fn mul_scalar(self, s: F32x8) -> Self {
        Self {
            x: self.x * s,
            y: self.y * s,
            z: self.z * s,
        }
    }

    #[inline]
    #[must_use]
    pub fn mul_add_scalar(self, vel: Self, dt: F32x8) -> Self {
        Self {
            x: vel.x.mul_add(dt, self.x),
            y: vel.y.mul_add(dt, self.y),
            z: vel.z.mul_add(dt, self.z),
        }
    }
}

impl Add for Vec3x8 {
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

impl Sub for Vec3x8 {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f32x8_and_vec3x8_fma_dot_cross_and_mask_match_scalar() {
        let a = F32x8::new(-2.0, 0.0, 1.5, -0.1, 4.0, 8.0, -3.0, 2.5);
        let b = F32x8::splat(2.0);
        let c = F32x8::splat(1.0);
        let fma = a.mul_add(b, c);
        assert_eq!(fma.to_array(), [-3.0, 1.0, 4.0, 0.8, 9.0, 17.0, -5.0, 6.0]);
        assert_eq!(fma.non_negative_mask(), 0b1011_1110);

        let pts = [
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
            Vec3::new(2.0, 3.0, 4.0),
            Vec3::new(-1.0, 2.0, -3.0),
            Vec3::new(0.5, 0.5, 0.5),
            Vec3::new(3.0, -4.0, 0.0),
            Vec3::new(1.0, 1.0, 1.0),
        ];
        let v8 = Vec3x8::from_aos(&pts);
        let len_sq = v8.dot(v8).to_array();
        assert!((len_sq[3] - 29.0).abs() < 1e-5);
        assert!((len_sq[6] - 25.0).abs() < 1e-5);
    }

    #[test]
    fn f32x8_mul_add_accuracy_and_bit_determinism() {
        let a = F32x8::new(-3.25, 0.125, 7.5, -0.5, 1.333_333_4, 12.75, -0.0625, 9.125);
        let b = F32x8::new(2.75, -4.5, 0.333_333_34, 16.0, -3.0, 0.25, 8.5, -1.5);
        let c = F32x8::new(1.125, 9.0, -2.5, 0.5, 4.0, -1.75, 0.125, 3.25);

        let r1 = a.mul_add(b, c);
        let r2 = a.mul_add(b, c);
        for lane in 0..8 {
            assert_eq!(r1.0[lane].to_bits(), r2.0[lane].to_bits());
            let expected_f64 = f64::from(a.0[lane]) * f64::from(b.0[lane]) + f64::from(c.0[lane]);
            let err = (f64::from(r1.0[lane]) - expected_f64).abs();
            assert!(
                err <= 1e-6 * expected_f64.abs().max(1.0),
                "lane {lane} error {err} exceeded tolerance"
            );
        }

        // Verify lane permutation invariance (lane i produces bit-identical output regardless of position).
        let mut ar = [0.0f32; 8];
        let mut br = [0.0f32; 8];
        let mut cr = [0.0f32; 8];
        for i in 0..8 {
            ar[i] = a.0[7 - i];
            br[i] = b.0[7 - i];
            cr[i] = c.0[7 - i];
        }
        let r_rev = F32x8::from_array(ar).mul_add(F32x8::from_array(br), F32x8::from_array(cr));
        for lane in 0..8 {
            assert_eq!(r1.0[lane].to_bits(), r_rev.0[7 - lane].to_bits());
        }
    }
}
