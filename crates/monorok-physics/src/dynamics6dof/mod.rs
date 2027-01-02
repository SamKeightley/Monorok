//! 6-DOF rotational inertia, quaternion integration, collision layers, axis locks,
//! spatial query filters, joint descriptors, and contact/joint solvers (`PHY-002`, `PHY-004`).

mod contacts;
mod joints;

#[cfg(test)]
pub(crate) use contacts::solve_6dof_position_ngs;
pub(crate) use contacts::{
    apply_manifold_warmstart, manifold_tangent_basis, solve_6dof_contact_impulse,
    solve_6dof_position_ngs_with_inertia,
};
pub(crate) use joints::{decompose_swing_twist, solve_joint_pair, solve_joint_position_ngs};
use monorok_core::{Quat, Vec3};

use crate::{BodyHandle, ColliderShape};

/// Column-major 3×3 matrix used for world-space rotational inertia tensors (`PHY-004`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Mat3 {
    pub cols: [Vec3; 3],
}

impl Default for Mat3 {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl Mat3 {
    pub const ZERO: Self = Self {
        cols: [Vec3::ZERO, Vec3::ZERO, Vec3::ZERO],
    };
    pub const IDENTITY: Self = Self {
        cols: [Vec3::X, Vec3::Y, Vec3::Z],
    };

    #[must_use]
    pub const fn from_diagonal(diag: Vec3) -> Self {
        Self {
            cols: [
                Vec3::new(diag.x, 0.0, 0.0),
                Vec3::new(0.0, diag.y, 0.0),
                Vec3::new(0.0, 0.0, diag.z),
            ],
        }
    }

    #[must_use]
    pub fn from_quat(q: Quat) -> Self {
        let n = q.normalize();
        let x2 = n.x + n.x;
        let y2 = n.y + n.y;
        let z2 = n.z + n.z;
        let xx = n.x * x2;
        let xy = n.x * y2;
        let xz = n.x * z2;
        let yy = n.y * y2;
        let yz = n.y * z2;
        let zz = n.z * z2;
        let wx = n.w * x2;
        let wy = n.w * y2;
        let wz = n.w * z2;
        Self {
            cols: [
                Vec3::new(1.0 - (yy + zz), xy + wz, xz - wy),
                Vec3::new(xy - wz, 1.0 - (xx + zz), yz + wx),
                Vec3::new(xz + wy, yz - wx, 1.0 - (xx + yy)),
            ],
        }
    }

    #[must_use]
    pub const fn transpose(self) -> Self {
        let [c0, c1, c2] = self.cols;
        Self {
            cols: [
                Vec3::new(c0.x, c1.x, c2.x),
                Vec3::new(c0.y, c1.y, c2.y),
                Vec3::new(c0.z, c1.z, c2.z),
            ],
        }
    }

    #[must_use]
    pub fn mul_vec3(self, v: Vec3) -> Vec3 {
        self.cols[0] * v.x + self.cols[1] * v.y + self.cols[2] * v.z
    }

    #[must_use]
    pub fn mul_mat3(self, rhs: Self) -> Self {
        Self {
            cols: [
                self.mul_vec3(rhs.cols[0]),
                self.mul_vec3(rhs.cols[1]),
                self.mul_vec3(rhs.cols[2]),
            ],
        }
    }
}

/// Computes analytical principal inverse moments of inertia `(1/Ix, 1/Iy, 1/Iz)` (`PHY-004`).
#[must_use]
pub fn compute_local_inv_inertia(shape: ColliderShape, inv_mass: f32) -> Vec3 {
    if inv_mass <= 0.0 {
        return Vec3::ZERO;
    }
    let mass = 1.0 / inv_mass;
    match shape {
        ColliderShape::Sphere { radius } => {
            let r2 = (radius * radius).max(1e-4);
            let inertia = 0.4 * mass * r2;
            Vec3::splat(1.0 / inertia)
        }
        ColliderShape::Box { half_extents: h } => {
            let sx2 = 4.0 * h.x * h.x;
            let sy2 = 4.0 * h.y * h.y;
            let sz2 = 4.0 * h.z * h.z;
            let k = mass / 12.0;
            let ix = (k * (sy2 + sz2)).max(1e-5);
            let iy = (k * (sx2 + sz2)).max(1e-5);
            let iz = (k * (sx2 + sy2)).max(1e-5);
            Vec3::new(1.0 / ix, 1.0 / iy, 1.0 / iz)
        }
        ColliderShape::Capsule {
            half_height,
            radius,
        } => {
            let r2 = (radius * radius).max(1e-4);
            let h_total = 2.0 * (half_height + radius);
            let iy = (0.5 * mass * r2).max(1e-5);
            let ixz = ((mass / 12.0) * (3.0 * r2 + h_total * h_total)).max(1e-5);
            Vec3::new(1.0 / ixz, 1.0 / iy, 1.0 / ixz)
        }
        ColliderShape::Cylinder {
            half_height,
            radius,
        } => {
            let r2 = (radius * radius).max(1e-4);
            let h_total = 2.0 * half_height;
            let iy = (0.5 * mass * r2).max(1e-5);
            let ixz = ((mass / 12.0) * (3.0 * r2 + h_total * h_total)).max(1e-5);
            Vec3::new(1.0 / ixz, 1.0 / iy, 1.0 / ixz)
        }
        ColliderShape::ConvexHull { .. } | ColliderShape::Compound { .. } => {
            let inertia = (0.4 * mass * 0.25).max(1e-5);
            Vec3::splat(1.0 / inertia)
        }
        ColliderShape::TriMesh { .. } | ColliderShape::HeightField { .. } => Vec3::ZERO,
    }
}

/// Transforms local diagonal inverse inertia into world space: `R * diag(I_local^-1) * R^T` (`PHY-004`).
#[inline]
#[must_use]
pub fn world_inv_inertia_tensor(orientation: Quat, inv_inertia_local: Vec3) -> Mat3 {
    if inv_inertia_local == Vec3::ZERO {
        return Mat3::ZERO;
    }
    let r = Mat3::from_quat(orientation);
    let c0 = r.cols[0];
    let c1 = r.cols[1];
    let c2 = r.cols[2];
    let s0 = c0 * inv_inertia_local.x;
    let s1 = c1 * inv_inertia_local.y;
    let s2 = c2 * inv_inertia_local.z;
    // `M = [s0, s1, s2] * R^T` where row k of R^T is `(c0[k], c1[k], c2[k])`.
    Mat3 {
        cols: [
            s0 * c0.x + s1 * c1.x + s2 * c2.x,
            s0 * c0.y + s1 * c1.y + s2 * c2.y,
            s0 * c0.z + s1 * c1.z + s2 * c2.z,
        ],
    }
}

/// Integrates world-space `angular_velocity` (rad/s) into unit `orientation` over `dt` (`PHY-004`).
#[must_use]
pub fn integrate_orientation(orientation: Quat, angular_velocity: Vec3, dt: f32) -> Quat {
    let w_len = angular_velocity.length();
    if w_len <= 1e-7 {
        return orientation;
    }
    let axis = angular_velocity / w_len;
    let (s, c) = (0.5 * w_len * dt).sin_cos();
    let dq = Quat {
        x: axis.x * s,
        y: axis.y * s,
        z: axis.z * s,
        w: c,
    };
    (dq * orientation).normalize()
}

/// 32-bit membership and filter bitmasks mirroring Avian's `CollisionLayers` (`PHY-005`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CollisionLayers {
    pub memberships: u32,
    pub filters: u32,
}

impl Default for CollisionLayers {
    fn default() -> Self {
        Self::DEFAULT
    }
}

impl CollisionLayers {
    pub const DEFAULT: Self = Self {
        memberships: u32::MAX,
        filters: u32::MAX,
    };

    #[must_use]
    pub const fn new(memberships: u32, filters: u32) -> Self {
        Self {
            memberships,
            filters,
        }
    }

    #[must_use]
    pub const fn interacts_with(self, other: Self) -> bool {
        (self.memberships & other.filters) != 0 && (other.memberships & self.filters) != 0
    }
}

/// Translational and rotational degree-of-freedom lock bitmask mirroring Avian's `LockedAxes` (`PHY-004`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LockedAxes(pub u8);

impl LockedAxes {
    pub const NONE: Self = Self(0);
    pub const TRANSLATION_X: u8 = 1 << 0;
    pub const TRANSLATION_Y: u8 = 1 << 1;
    pub const TRANSLATION_Z: u8 = 1 << 2;
    pub const ROTATION_X: u8 = 1 << 3;
    pub const ROTATION_Y: u8 = 1 << 4;
    pub const ROTATION_Z: u8 = 1 << 5;
    pub const TRANSLATION_LOCKED: Self =
        Self(Self::TRANSLATION_X | Self::TRANSLATION_Y | Self::TRANSLATION_Z);
    pub const ROTATION_LOCKED: Self = Self(Self::ROTATION_X | Self::ROTATION_Y | Self::ROTATION_Z);

    #[must_use]
    pub const fn with(self, flag: u8) -> Self {
        Self(self.0 | flag)
    }

    #[must_use]
    pub const fn filter_linear(self, v: Vec3) -> Vec3 {
        Vec3::new(
            if (self.0 & Self::TRANSLATION_X) != 0 {
                0.0
            } else {
                v.x
            },
            if (self.0 & Self::TRANSLATION_Y) != 0 {
                0.0
            } else {
                v.y
            },
            if (self.0 & Self::TRANSLATION_Z) != 0 {
                0.0
            } else {
                v.z
            },
        )
    }

    #[must_use]
    pub const fn filter_angular(self, w: Vec3) -> Vec3 {
        Vec3::new(
            if (self.0 & Self::ROTATION_X) != 0 {
                0.0
            } else {
                w.x
            },
            if (self.0 & Self::ROTATION_Y) != 0 {
                0.0
            } else {
                w.y
            },
            if (self.0 & Self::ROTATION_Z) != 0 {
                0.0
            } else {
                w.z
            },
        )
    }
}

/// Deterministic contact lifecycle event emitted by solid and sensor colliders (`PHY-005`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CollisionEvent {
    Started(BodyHandle, BodyHandle),
    Persisting(BodyHandle, BodyHandle),
    Ended(BodyHandle, BodyHandle),
}

/// Layer mask, body exclusion, and sensor visibility filter for `SpatialQuery` casts and overlaps (`PHY-006`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpatialQueryFilter {
    pub mask: u32,
    pub excluded: Option<BodyHandle>,
    /// When `true` (the default), bodies marked `is_sensor = true` are skipped by spatial queries.
    pub exclude_sensors: bool,
}

impl Default for SpatialQueryFilter {
    fn default() -> Self {
        Self::DEFAULT
    }
}

impl SpatialQueryFilter {
    pub const DEFAULT: Self = Self {
        mask: u32::MAX,
        excluded: None,
        exclude_sensors: true,
    };

    #[must_use]
    pub const fn with_mask(mut self, mask: u32) -> Self {
        self.mask = mask;
        self
    }

    #[must_use]
    pub const fn without_body(mut self, body: BodyHandle) -> Self {
        self.excluded = Some(body);
        self
    }

    /// Configures whether sensor volumes (`RigidBodyState::is_sensor`) are included in query results.
    #[must_use]
    pub const fn with_sensors(mut self, include_sensors: bool) -> Self {
        self.exclude_sensors = !include_sensors;
        self
    }

    #[must_use]
    pub fn matches(self, handle: BodyHandle, layers: CollisionLayers) -> bool {
        self.excluded != Some(handle) && (layers.memberships & self.mask) != 0
    }

    #[must_use]
    pub fn matches_body(
        self,
        handle: BodyHandle,
        layers: CollisionLayers,
        is_sensor: bool,
    ) -> bool {
        (!self.exclude_sensors || !is_sensor) && self.matches(handle, layers)
    }
}

/// Rest-pose relative orientation, optional local anchor offsets, and unwrapped continuous
/// joint angle captured/updated for a [`JointConstraint`] inside [`crate::PhysicsWorld`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct JointRestFrame {
    pub q_ref: Quat,
    pub anchor_a: Vec3,
    pub anchor_b: Vec3,
    pub continuous_angle: f32,
}

impl Default for JointRestFrame {
    fn default() -> Self {
        Self {
            q_ref: Quat::IDENTITY,
            anchor_a: Vec3::ZERO,
            anchor_b: Vec3::ZERO,
            continuous_angle: 0.0,
        }
    }
}

/// Unwraps `wrapped_angle` (`[-PI, PI]`) into the continuous branch nearest `prev_angle`.
#[inline]
#[must_use]
pub(crate) fn unwrap_continuous_angle(prev_angle: f32, wrapped_angle: f32) -> f32 {
    if !prev_angle.is_finite() || !wrapped_angle.is_finite() {
        return 0.0;
    }
    let tau = std::f32::consts::TAU;
    let pi = std::f32::consts::PI;
    let mut delta = wrapped_angle - prev_angle;
    delta -= (delta / tau).round() * tau;
    if delta > pi {
        delta -= tau;
    } else if delta <= -pi {
        delta += tau;
    }
    prev_angle + delta
}

/// Per-substep accumulated XPBD Lagrange multipliers for a [`JointConstraint`] (`0` heap allocs).
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct JointLambdaState {
    pub linear: [f32; 3],
    pub angular: [f32; 3],
    pub damping: [f32; 3],
    pub limit_min: f32,
    pub limit_max: f32,
}

/// Full articulated joint suite mirroring Avian's constraint types (`PHY-007`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum JointConstraint {
    Fixed {
        body_a: BodyHandle,
        body_b: BodyHandle,
        local_offset: Vec3,
        target_rot_offset: Quat,
    },
    Spherical {
        body_a: BodyHandle,
        body_b: BodyHandle,
        anchor_a: Vec3,
        anchor_b: Vec3,
    },
    Revolute {
        body_a: BodyHandle,
        body_b: BodyHandle,
        anchor_a: Vec3,
        anchor_b: Vec3,
        hinge_axis: Vec3,
        min_angle: f32,
        max_angle: f32,
        motor_target_vel: f32,
        motor_strength: f32,
    },
    Prismatic {
        body_a: BodyHandle,
        body_b: BodyHandle,
        slider_axis: Vec3,
        min_distance: f32,
        max_distance: f32,
    },
    /// Swing-twist constraint for ragdoll shoulders, hips, spines, and necks (`PHY-007`).
    SwingTwist {
        body_a: BodyHandle,
        body_b: BodyHandle,
        anchor_a: Vec3,
        anchor_b: Vec3,
        twist_axis: Vec3,
        max_swing_rad: f32,
        min_twist_rad: f32,
        max_twist_rad: f32,
    },
    /// Bilateral/bounded distance rod or rope constraint with `XPBD` stiffness (`PHY-001`, `PHY-007`).
    Distance {
        body_a: BodyHandle,
        body_b: BodyHandle,
        anchor_a: Vec3,
        anchor_b: Vec3,
        min_distance: f32,
        max_distance: f32,
        stiffness: f32,
    },
}

impl JointConstraint {
    #[must_use]
    pub const fn bodies(&self) -> (BodyHandle, BodyHandle) {
        match *self {
            Self::Fixed { body_a, body_b, .. }
            | Self::Spherical { body_a, body_b, .. }
            | Self::Revolute { body_a, body_b, .. }
            | Self::Prismatic { body_a, body_b, .. }
            | Self::SwingTwist { body_a, body_b, .. }
            | Self::Distance { body_a, body_b, .. } => (body_a, body_b),
        }
    }
}
