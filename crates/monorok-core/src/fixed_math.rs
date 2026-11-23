//! Deterministic `Q16.16` signed fixed-point scalar (`Fix32`) and 2D/3D vector math (`DET-002`)
//! for bit-exact RTS lockstep simulations with zero IEEE-754 floating-point instructions.

use std::fmt;
use std::ops::{Add, AddAssign, Div, Mul, Neg, Sub, SubAssign};

/// Signed 32-bit `Q16.16` fixed-point number (`1` integer unit = `65,536` raw ticks, resolution `~1.5e-5`).
#[derive(Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Fix32(pub i32);

impl Fix32 {
    pub const FRAC_BITS: u32 = 16;
    pub const ZERO: Self = Self(0);
    pub const ONE: Self = Self(1 << Self::FRAC_BITS);
    pub const HALF: Self = Self(1 << (Self::FRAC_BITS - 1));

    #[must_use]
    pub const fn from_raw(raw: i32) -> Self {
        Self(raw)
    }

    #[must_use]
    pub const fn from_int(val: i32) -> Self {
        Self(val.saturating_mul(1 << Self::FRAC_BITS))
    }

    #[must_use]
    pub fn from_f32(val: f32) -> Self {
        let scaled = (f64::from(val) * f64::from(1u32 << Self::FRAC_BITS)).round();
        Self(scaled.clamp(f64::from(i32::MIN), f64::from(i32::MAX)) as i32)
    }

    #[must_use]
    pub fn to_f32(self) -> f32 {
        (self.0 as f32) / ((1u32 << Self::FRAC_BITS) as f32)
    }

    #[must_use]
    pub const fn abs(self) -> Self {
        Self(self.0.saturating_abs())
    }

    #[must_use]
    pub const fn min(self, other: Self) -> Self {
        if self.0 < other.0 {
            self
        } else {
            other
        }
    }

    #[must_use]
    pub const fn max(self, other: Self) -> Self {
        if self.0 > other.0 {
            self
        } else {
            other
        }
    }

    #[must_use]
    pub const fn clamp(self, lo: Self, hi: Self) -> Self {
        self.max(lo).min(hi)
    }

    /// Exact integer-only `Q16.16` square root via bit-by-bit restoring algorithm (`DET-002`).
    #[must_use]
    pub const fn sqrt(self) -> Self {
        if self.0 <= 0 {
            return Self::ZERO;
        }
        let mut num = (self.0 as u64) << Self::FRAC_BITS;
        let mut res = 0u64;
        let mut bit = 1u64 << 62;
        while bit > num {
            bit >>= 2;
        }
        while bit != 0 {
            if num >= res + bit {
                num -= res + bit;
                res = (res >> 1) + bit;
            } else {
                res >>= 1;
            }
            bit >>= 2;
        }
        Self(if res > i32::MAX as u64 {
            i32::MAX
        } else {
            res as i32
        })
    }
}

impl fmt::Debug for Fix32 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Fix32({:.4})", self.to_f32())
    }
}

impl Add for Fix32 {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        Self(self.0.saturating_add(rhs.0))
    }
}

impl AddAssign for Fix32 {
    fn add_assign(&mut self, rhs: Self) {
        self.0 = self.0.saturating_add(rhs.0);
    }
}

impl Sub for Fix32 {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        Self(self.0.saturating_sub(rhs.0))
    }
}

impl SubAssign for Fix32 {
    fn sub_assign(&mut self, rhs: Self) {
        self.0 = self.0.saturating_sub(rhs.0);
    }
}

impl Neg for Fix32 {
    type Output = Self;
    fn neg(self) -> Self {
        Self(self.0.saturating_neg())
    }
}

impl Mul for Fix32 {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self {
        let prod = (i64::from(self.0) * i64::from(rhs.0)) >> Self::FRAC_BITS;
        Self(prod.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32)
    }
}

impl Div for Fix32 {
    type Output = Self;
    fn div(self, rhs: Self) -> Self {
        if rhs.0 == 0 {
            return if self.0 >= 0 {
                Self(i32::MAX)
            } else {
                Self(i32::MIN)
            };
        }
        let num = (i64::from(self.0)) << Self::FRAC_BITS;
        let quot = num / i64::from(rhs.0);
        Self(quot.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32)
    }
}

/// Deterministic `Q16.16` 2D vector for lockstep RTS unit positions and velocities.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct FixVec2 {
    pub x: Fix32,
    pub y: Fix32,
}

impl FixVec2 {
    pub const ZERO: Self = Self {
        x: Fix32::ZERO,
        y: Fix32::ZERO,
    };

    #[must_use]
    pub const fn new(x: Fix32, y: Fix32) -> Self {
        Self { x, y }
    }

    #[must_use]
    pub fn dot(self, rhs: Self) -> Fix32 {
        let sum = ((i64::from(self.x.0) * i64::from(rhs.x.0))
            + (i64::from(self.y.0) * i64::from(rhs.y.0)))
            >> Fix32::FRAC_BITS;
        Fix32(sum.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32)
    }

    #[must_use]
    pub fn length(self) -> Fix32 {
        let sq = ((i64::from(self.x.0) * i64::from(self.x.0))
            + (i64::from(self.y.0) * i64::from(self.y.0)))
            >> Fix32::FRAC_BITS;
        if sq <= 0 {
            return Fix32::ZERO;
        }
        let clamped = sq.min(i64::from(i32::MAX)) as i32;
        Fix32(clamped).sqrt()
    }

    #[must_use]
    pub fn normalize_or_zero(self) -> Self {
        let len = self.length();
        if len.0 <= 4 {
            Self::ZERO
        } else {
            Self {
                x: self.x / len,
                y: self.y / len,
            }
        }
    }
}

impl Add for FixVec2 {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        Self::new(self.x + rhs.x, self.y + rhs.y)
    }
}

impl Sub for FixVec2 {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        Self::new(self.x - rhs.x, self.y - rhs.y)
    }
}

impl Mul<Fix32> for FixVec2 {
    type Output = Self;
    fn mul(self, s: Fix32) -> Self {
        Self::new(self.x * s, self.y * s)
    }
}
