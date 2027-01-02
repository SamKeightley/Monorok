//! 64-bit sector + local `f32` large-world coordinates (`MATH-003`) and `libm`-independent
//! deterministic polynomial trigonometry (`DET-002`).

use std::f32::consts::{FRAC_PI_2, FRAC_PI_4, PI, TAU};

use crate::Vec3;

/// Large-world position splitting coordinates into `i64` 1024-metre sectors plus a sub-sector
/// `f32` offset in `[-512.0, +512.0)`, preserving sub-millimetre precision across planetary scales (`MATH-003`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct WorldPos64 {
    pub sector_x: i64,
    pub sector_y: i64,
    pub sector_z: i64,
    pub local: Vec3,
}

impl WorldPos64 {
    pub const SECTOR_SIZE_METRES: f32 = 1024.0;
    const HALF_SECTOR: f32 = 512.0;

    #[must_use]
    pub fn new(sector_x: i64, sector_y: i64, sector_z: i64, local: Vec3) -> Self {
        let mut pos = Self {
            sector_x,
            sector_y,
            sector_z,
            local,
        };
        pos.rebalance();
        pos
    }

    #[must_use]
    pub fn from_f64(x: f64, y: f64, z: f64) -> Self {
        let s = f64::from(Self::SECTOR_SIZE_METRES);
        let sx = (x / s).round() as i64;
        let sy = (y / s).round() as i64;
        let sz = (z / s).round() as i64;
        Self::new(
            sx,
            sy,
            sz,
            Vec3::new(
                (x - (sx as f64) * s) as f32,
                (y - (sy as f64) * s) as f32,
                (z - (sz as f64) * s) as f32,
            ),
        )
    }

    pub fn translate(&mut self, delta: Vec3) {
        self.local += delta;
        self.rebalance();
    }

    #[must_use]
    pub fn x_f64(self) -> f64 {
        (self.sector_x as f64) * f64::from(Self::SECTOR_SIZE_METRES) + f64::from(self.local.x)
    }

    #[must_use]
    pub fn y_f64(self) -> f64 {
        (self.sector_y as f64) * f64::from(Self::SECTOR_SIZE_METRES) + f64::from(self.local.y)
    }

    #[must_use]
    pub fn z_f64(self) -> f64 {
        (self.sector_z as f64) * f64::from(Self::SECTOR_SIZE_METRES) + f64::from(self.local.z)
    }

    fn rebalance_axis(sector: &mut i64, offset: &mut f32) {
        if !offset.is_finite() {
            *offset = 0.0;
            return;
        }
        if *offset >= Self::HALF_SECTOR || *offset < -Self::HALF_SECTOR {
            let shift_f = ((f64::from(*offset) + 512.0) / 1024.0).floor();
            if shift_f >= (i64::MAX as f64) {
                *sector = sector.saturating_add(i64::MAX);
                *offset = 0.0;
                return;
            }
            if shift_f <= (i64::MIN as f64) {
                *sector = sector.saturating_sub(i64::MAX);
                *offset = 0.0;
                return;
            }
            let shift = shift_f as i64;
            *sector = sector.saturating_add(shift);
            let rem = f64::from(*offset) - (shift as f64) * 1024.0;
            *offset = rem as f32;
            // Guard rare `f64 -> f32` rounding up to `+512.0` at the upper boundary.
            if *offset >= Self::HALF_SECTOR {
                *offset -= Self::SECTOR_SIZE_METRES;
                *sector = sector.saturating_add(1);
            } else if *offset < -Self::HALF_SECTOR {
                *offset += Self::SECTOR_SIZE_METRES;
                *sector = sector.saturating_sub(1);
            }
        }
    }

    pub fn rebalance(&mut self) {
        Self::rebalance_axis(&mut self.sector_x, &mut self.local.x);
        Self::rebalance_axis(&mut self.sector_y, &mut self.local.y);
        Self::rebalance_axis(&mut self.sector_z, &mut self.local.z);
    }

    /// Computes exact camera-relative `f32` position (`self - camera_origin`) with zero catastrophic
    /// cancellation even millions of metres from the world origin (`MATH-003`).
    #[must_use]
    pub fn relative_to(self, camera_origin: Self) -> Vec3 {
        let dx_sec = (self.sector_x - camera_origin.sector_x) as f32;
        let dy_sec = (self.sector_y - camera_origin.sector_y) as f32;
        let dz_sec = (self.sector_z - camera_origin.sector_z) as f32;
        Vec3::new(
            dx_sec * Self::SECTOR_SIZE_METRES + (self.local.x - camera_origin.local.x),
            dy_sec * Self::SECTOR_SIZE_METRES + (self.local.y - camera_origin.local.y),
            dz_sec * Self::SECTOR_SIZE_METRES + (self.local.z - camera_origin.local.z),
        )
    }
}

/// Cross-platform deterministic sine approximation (`DET-002`) avoiding OS `libm` ULP variance.
///
/// Uses range reduction to `[-PI/2, PI/2]` followed by an 11th-order Taylor polynomial (`max error < 1e-7`).
#[must_use]
pub fn det_sin(radians: f32) -> f32 {
    if !radians.is_finite() {
        return 0.0;
    }
    let mut x = radians % TAU;
    if x > PI {
        x -= TAU;
    } else if x < -PI {
        x += TAU;
    }
    // Fold `[-PI, PI]` onto `[-PI/2, PI/2]` using symmetry `sin(PI - x) = sin(x)`.
    if x > FRAC_PI_2 {
        x = PI - x;
    } else if x < -FRAC_PI_2 {
        x = -PI - x;
    }
    let x2 = x * x;
    x * (1.0
        + x2 * (-1.0 / 6.0
            + x2 * (1.0 / 120.0
                + x2 * (-1.0 / 5_040.0 + x2 * (1.0 / 362_880.0 - x2 * (1.0 / 39_916_800.0))))))
}

/// Cross-platform deterministic cosine approximation (`DET-002`) avoiding OS `libm` ULP variance.
#[must_use]
pub fn det_cos(radians: f32) -> f32 {
    if !radians.is_finite() {
        return 1.0;
    }
    det_sin(radians + FRAC_PI_2)
}

#[inline]
fn det_atan_unit(z: f32) -> f32 {
    // Fold `[0, 1]` onto `[0, tan(pi/8)]` (`~0.41421356`) via `atan(z) = pi/4 + atan((z-1)/(z+1))`.
    const TAN_PI_8: f32 = 0.414_213_56;
    let (u, offset) = if z > TAN_PI_8 {
        ((z - 1.0) / (z + 1.0), FRAC_PI_4)
    } else {
        (z, 0.0)
    };
    let u2 = u * u;
    let poly = u
        * (1.0
            + u2 * (-1.0 / 3.0
                + u2 * (1.0 / 5.0
                    + u2 * (-1.0 / 7.0
                        + u2 * (1.0 / 9.0 + u2 * (-1.0 / 11.0 + u2 * (1.0 / 13.0)))))));
    offset + poly
}

/// Cross-platform deterministic four-quadrant `atan2(y, x)` approximation (`DET-002`) avoiding
/// OS `libm` ULP variance (`max error < 2e-7` across `[-PI, PI]`).
#[must_use]
pub fn det_atan2(y: f32, x: f32) -> f32 {
    if !y.is_finite() || !x.is_finite() {
        return 0.0;
    }
    let ax = x.abs();
    let ay = y.abs();
    if ax == 0.0 && ay == 0.0 {
        return 0.0;
    }
    let angle = if ay <= ax {
        det_atan_unit(ay / ax)
    } else {
        FRAC_PI_2 - det_atan_unit(ax / ay)
    };
    if x >= 0.0 {
        if y >= 0.0 {
            angle
        } else {
            -angle
        }
    } else if y >= 0.0 {
        PI - angle
    } else {
        angle - PI
    }
}
