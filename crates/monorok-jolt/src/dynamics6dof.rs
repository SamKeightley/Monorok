//! Full 6-DOF rotational dynamics (`Mat3` inertia tensors, `Quat` orientation integration,
//! lever-arm contact impulses `r × J`, `LockedAxes`), 32-bit `CollisionLayers`, `CollisionEvent`s,
//! `SpatialQueryFilter`, and `Fixed`/`Spherical`/`Revolute`/`Prismatic` joints (`PHY-004`..`PHY-007`).

use monorok_core::{Quat, Vec2, Vec3};

use crate::{BodyHandle, ColliderShape, ContactManifold, RigidBodyState};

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
#[must_use]
pub fn world_inv_inertia_tensor(orientation: Quat, inv_inertia_local: Vec3) -> Mat3 {
    if inv_inertia_local == Vec3::ZERO {
        return Mat3::ZERO;
    }
    let r = Mat3::from_quat(orientation);
    r.mul_mat3(Mat3::from_diagonal(inv_inertia_local))
        .mul_mat3(r.transpose())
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

/// Layer mask and entity/body exclusion filter for `SpatialQuery` casts and overlaps (`PHY-006`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpatialQueryFilter {
    pub mask: u32,
    pub excluded: Option<BodyHandle>,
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

    #[must_use]
    pub fn matches(self, handle: BodyHandle, layers: CollisionLayers) -> bool {
        self.excluded != Some(handle) && (layers.memberships & self.mask) != 0
    }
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
    /// Jolt `SwingTwistConstraint` for ragdoll shoulders, hips, spines, and necks (`PHY-007`).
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
}

impl JointConstraint {
    #[must_use]
    pub const fn bodies(&self) -> (BodyHandle, BodyHandle) {
        match *self {
            Self::Fixed { body_a, body_b, .. }
            | Self::Spherical { body_a, body_b, .. }
            | Self::Revolute { body_a, body_b, .. }
            | Self::Prismatic { body_a, body_b, .. }
            | Self::SwingTwist { body_a, body_b, .. } => (body_a, body_b),
        }
    }
}

fn effective_friction_arm(
    body: &RigidBodyState,
    r: Vec3,
    normal: Vec3,
    j_n: f32,
    jt_abs: f32,
) -> Vec3 {
    let ColliderShape::Box { half_extents: h } = body.shape else {
        return r;
    };
    if jt_abs <= 1e-6 {
        return Vec3::ZERO;
    }
    let support_w = if normal.y.abs() > 0.7 {
        h.x.min(h.z)
    } else if normal.x.abs() > 0.7 {
        h.y.min(h.z)
    } else {
        h.x.min(h.y)
    };
    let lever_len = r.length().max(1e-5);
    let counter_arm = support_w * (j_n / jt_abs);
    let scale = ((lever_len - counter_arm).max(0.0)) / lever_len;
    r * scale
}

#[must_use]
pub(crate) fn manifold_tangent_basis(normal: Vec3) -> (Vec3, Vec3) {
    let ref_axis = if normal.x.abs() < 0.9 {
        Vec3::X
    } else {
        Vec3::Y
    };
    let t1 = normal.cross(ref_axis).normalize_or_zero();
    let t2 = normal.cross(t1).normalize_or_zero();
    (t1, t2)
}

/// Applies cached previous-frame normal and tangential impulses at substep start (`PHY-004`).
pub(crate) fn apply_manifold_warmstart(
    m: &ContactManifold,
    a: &mut RigidBodyState,
    b: &mut RigidBodyState,
) {
    if a.inv_mass + b.inv_mass <= 0.0 {
        return;
    }
    let i_a = world_inv_inertia_tensor(
        a.orientation,
        a.locked_axes.filter_angular(a.inv_inertia_local),
    );
    let i_b = world_inv_inertia_tensor(
        b.orientation,
        b.locked_axes.filter_angular(b.inv_inertia_local),
    );
    let (t1, t2) = manifold_tangent_basis(m.normal);

    for idx in 0..usize::from(m.point_count) {
        let jn = m.normal_impulses[idx];
        let jt = m.tangent_impulses[idx];
        if jn == 0.0 && jt == Vec2::ZERO {
            continue;
        }
        let pt = m.points[idx];
        let r_a = pt - a.position;
        let r_b = pt - b.position;
        let imp = m.normal * jn + t1 * jt.x + t2 * jt.y;
        a.velocity = a.locked_axes.filter_linear(a.velocity - imp * a.inv_mass);
        b.velocity = b.locked_axes.filter_linear(b.velocity + imp * b.inv_mass);
        a.angular_velocity = a
            .locked_axes
            .filter_angular(a.angular_velocity - i_a.mul_vec3(r_a.cross(imp)));
        b.angular_velocity = b
            .locked_axes
            .filter_angular(b.angular_velocity + i_b.mul_vec3(r_b.cross(imp)));
    }
}

/// Solves multi-point 6-DOF Sequential Impulses with accumulated normal & 2D Coulomb friction clamping (`PHY-004`).
pub(crate) fn solve_6dof_contact_impulse(
    m: &mut ContactManifold,
    a: &mut RigidBodyState,
    b: &mut RigidBodyState,
) {
    let inv_mass_sum = a.inv_mass + b.inv_mass;
    if inv_mass_sum <= 0.0 {
        return;
    }
    let i_a = world_inv_inertia_tensor(
        a.orientation,
        a.locked_axes.filter_angular(a.inv_inertia_local),
    );
    let i_b = world_inv_inertia_tensor(
        b.orientation,
        b.locked_axes.filter_angular(b.inv_inertia_local),
    );
    let (t1, t2) = manifold_tangent_basis(m.normal);
    let mu = (a.friction * b.friction).sqrt();

    for idx in 0..usize::from(m.point_count) {
        let pt = m.points[idx];
        let r_a = pt - a.position;
        let r_b = pt - b.position;

        let vel_a = a.velocity + a.angular_velocity.cross(r_a);
        let vel_b = b.velocity + b.angular_velocity.cross(r_b);
        let rv = vel_b - vel_a;
        let vel_normal = rv.dot(m.normal);

        let ra_cn = r_a.cross(m.normal);
        let rb_cn = r_b.cross(m.normal);
        let ang_n = i_a.mul_vec3(ra_cn).cross(r_a).dot(m.normal)
            + i_b.mul_vec3(rb_cn).cross(r_b).dot(m.normal);
        let eff_mass_n = (inv_mass_sum + ang_n).max(1e-6);

        let target_vn = m.restitution_bias[idx];
        let dj_n = (target_vn - vel_normal) / eff_mass_n;
        let old_jn = m.normal_impulses[idx];
        let new_jn = (old_jn + dj_n).max(0.0);
        let applied_jn = new_jn - old_jn;
        m.normal_impulses[idx] = new_jn;

        if applied_jn.abs() > 1e-8 {
            let normal_imp = m.normal * applied_jn;
            a.velocity = a
                .locked_axes
                .filter_linear(a.velocity - normal_imp * a.inv_mass);
            b.velocity = b
                .locked_axes
                .filter_linear(b.velocity + normal_imp * b.inv_mass);
            a.angular_velocity = a
                .locked_axes
                .filter_angular(a.angular_velocity - i_a.mul_vec3(r_a.cross(normal_imp)));
            b.angular_velocity = b
                .locked_axes
                .filter_angular(b.angular_velocity + i_b.mul_vec3(r_b.cross(normal_imp)));
        }

        if new_jn <= 0.0 || mu <= 0.0 {
            continue;
        }
        let rv_post = (b.velocity + b.angular_velocity.cross(r_b))
            - (a.velocity + a.angular_velocity.cross(r_a));
        let ra_ct1 = r_a.cross(t1);
        let rb_ct1 = r_b.cross(t1);
        let eff_mass_t1 = (inv_mass_sum
            + i_a.mul_vec3(ra_ct1).cross(r_a).dot(t1)
            + i_b.mul_vec3(rb_ct1).cross(r_b).dot(t1))
        .max(1e-6);

        let ra_ct2 = r_a.cross(t2);
        let rb_ct2 = r_b.cross(t2);
        let eff_mass_t2 = (inv_mass_sum
            + i_a.mul_vec3(ra_ct2).cross(r_a).dot(t2)
            + i_b.mul_vec3(rb_ct2).cross(r_b).dot(t2))
        .max(1e-6);

        let djt1 = -rv_post.dot(t1) / eff_mass_t1;
        let djt2 = -rv_post.dot(t2) / eff_mass_t2;
        let old_jt = m.tangent_impulses[idx];
        let mut new_jt = Vec2::new(old_jt.x + djt1, old_jt.y + djt2);
        let max_friction = mu * new_jn;
        let jt_len = new_jt.length();
        if jt_len > max_friction && jt_len > 1e-7 {
            new_jt = new_jt * (max_friction / jt_len);
        }
        let delta_jt = new_jt - old_jt;
        m.tangent_impulses[idx] = new_jt;

        let fric_imp = t1 * delta_jt.x + t2 * delta_jt.y;
        let jt_mag = fric_imp.length();
        if jt_mag > 1e-8 {
            let arm_a = effective_friction_arm(a, r_a, m.normal, new_jn, jt_mag);
            let arm_b = effective_friction_arm(b, r_b, m.normal, new_jn, jt_mag);
            a.velocity = a
                .locked_axes
                .filter_linear(a.velocity - fric_imp * a.inv_mass);
            b.velocity = b
                .locked_axes
                .filter_linear(b.velocity + fric_imp * b.inv_mass);
            a.angular_velocity = a
                .locked_axes
                .filter_angular(a.angular_velocity - i_a.mul_vec3(arm_a.cross(fric_imp)));
            b.angular_velocity = b
                .locked_axes
                .filter_angular(b.angular_velocity + i_b.mul_vec3(arm_b.cross(fric_imp)));
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn solve_revolute_joint(
    a: &mut RigidBodyState,
    b: &mut RigidBodyState,
    inv_sum: f32,
    anchor_a: Vec3,
    anchor_b: Vec3,
    hinge_axis: Vec3,
    min_angle: f32,
    max_angle: f32,
    motor_target_vel: f32,
    motor_strength: f32,
    dt: f32,
) {
    let axis = (a.orientation * hinge_axis).normalize_or_zero();
    let world_a = a.position + (a.orientation * anchor_a);
    let world_b = b.position + (b.orientation * anchor_b);
    let err = (world_b - world_a) / inv_sum;
    a.position += a.locked_axes.filter_linear(err * a.inv_mass);
    b.position -= b.locked_axes.filter_linear(err * b.inv_mass);
    if axis != Vec3::ZERO && b.inv_mass > 0.0 {
        let rel_w = b.angular_velocity - a.angular_velocity;
        let axial_vel = rel_w.dot(axis);
        let target_axial = if motor_strength > 0.0 {
            axial_vel + (motor_target_vel - axial_vel) * (motor_strength * dt).clamp(0.0, 1.0)
        } else {
            axial_vel
        };
        b.angular_velocity = b
            .locked_axes
            .filter_angular(a.angular_velocity + axis * target_axial);
        let twist = 2.0
            * Vec3::new(b.orientation.x, b.orientation.y, b.orientation.z)
                .dot(axis)
                .atan2(b.orientation.w);
        if twist < min_angle || twist > max_angle {
            let clamped = twist.clamp(min_angle, max_angle);
            let (s, c) = (0.5 * clamped).sin_cos();
            b.orientation = Quat {
                x: axis.x * s,
                y: axis.y * s,
                z: axis.z * s,
                w: c,
            }
            .normalize();
            b.angular_velocity = Vec3::ZERO;
        }
    }
}

/// Applies positional and angular impulses for a [`JointConstraint`] (`PHY-007`).
#[allow(clippy::too_many_lines)]
pub(crate) fn solve_joint_pair(
    joint: &JointConstraint,
    a: &mut RigidBodyState,
    b: &mut RigidBodyState,
    dt: f32,
) {
    let inv_sum = a.inv_mass + b.inv_mass;
    if inv_sum <= 0.0 {
        return;
    }
    match *joint {
        JointConstraint::Fixed {
            local_offset,
            target_rot_offset,
            ..
        } => {
            let target_pos_b = a.position + (a.orientation * local_offset);
            let corr = (target_pos_b - b.position) / inv_sum;
            a.position -= a.locked_axes.filter_linear(corr * a.inv_mass);
            if b.inv_mass > 0.0 {
                b.position += b.locked_axes.filter_linear(corr * b.inv_mass);
                b.orientation = (a.orientation * target_rot_offset).normalize();
                b.angular_velocity = a.angular_velocity;
            }
        }
        JointConstraint::Spherical {
            anchor_a, anchor_b, ..
        } => {
            let world_a = a.position + (a.orientation * anchor_a);
            let world_b = b.position + (b.orientation * anchor_b);
            let err = (world_b - world_a) / inv_sum;
            a.position += a.locked_axes.filter_linear(err * a.inv_mass);
            b.position -= b.locked_axes.filter_linear(err * b.inv_mass);
        }
        JointConstraint::Revolute {
            anchor_a,
            anchor_b,
            hinge_axis,
            min_angle,
            max_angle,
            motor_target_vel,
            motor_strength,
            ..
        } => solve_revolute_joint(
            a,
            b,
            inv_sum,
            anchor_a,
            anchor_b,
            hinge_axis,
            min_angle,
            max_angle,
            motor_target_vel,
            motor_strength,
            dt,
        ),
        JointConstraint::Prismatic {
            slider_axis,
            min_distance,
            max_distance,
            ..
        } => {
            let axis = (a.orientation * slider_axis).normalize_or_zero();
            if axis == Vec3::ZERO {
                return;
            }
            let delta = b.position - a.position;
            let clamped = delta.dot(axis).clamp(min_distance, max_distance);
            let corr = (delta - axis * clamped) / inv_sum;
            a.position += a.locked_axes.filter_linear(corr * a.inv_mass);
            b.position -= b.locked_axes.filter_linear(corr * b.inv_mass);
        }
        JointConstraint::SwingTwist {
            anchor_a,
            anchor_b,
            twist_axis,
            max_swing_rad,
            min_twist_rad,
            max_twist_rad,
            ..
        } => {
            let world_a = a.position + (a.orientation * anchor_a);
            let world_b = b.position + (b.orientation * anchor_b);
            let err = (world_b - world_a) / inv_sum;
            a.position += a.locked_axes.filter_linear(err * a.inv_mass);
            b.position -= b.locked_axes.filter_linear(err * b.inv_mass);

            // Decompose relative orientation `q_rel = conj(q_a) * q_b` into Swing * Twist around `twist_axis`!
            let axis_local = twist_axis.normalize_or_zero();
            if axis_local != Vec3::ZERO && b.inv_mass > 0.0 {
                let q_rel = (a.orientation.conjugate() * b.orientation).normalize();
                let q_vec = Vec3::new(q_rel.x, q_rel.y, q_rel.z);
                let proj = axis_local * q_vec.dot(axis_local);
                let mut twist_q = Quat {
                    x: proj.x,
                    y: proj.y,
                    z: proj.z,
                    w: q_rel.w,
                };
                let twist_len = (twist_q.x * twist_q.x
                    + twist_q.y * twist_q.y
                    + twist_q.z * twist_q.z
                    + twist_q.w * twist_q.w)
                    .sqrt();
                twist_q = if twist_len > 1e-6 {
                    Quat {
                        x: twist_q.x / twist_len,
                        y: twist_q.y / twist_len,
                        z: twist_q.z / twist_len,
                        w: twist_q.w / twist_len,
                    }
                } else {
                    Quat::IDENTITY
                };
                let mut swing_q = (q_rel * twist_q.conjugate()).normalize();
                if swing_q.w < 0.0 {
                    swing_q = Quat {
                        x: -swing_q.x,
                        y: -swing_q.y,
                        z: -swing_q.z,
                        w: -swing_q.w,
                    };
                }
                let swing_vec = Vec3::new(swing_q.x, swing_q.y, swing_q.z);
                let swing_sin = swing_vec.length();
                let swing_angle = 2.0 * swing_sin.atan2(swing_q.w);
                if swing_angle > max_swing_rad && swing_sin > 1e-6 {
                    let s_axis = swing_vec / swing_sin;
                    swing_q = Quat::from_axis_angle(s_axis, max_swing_rad);
                    b.angular_velocity *= 0.6;
                }

                let signed_twist = 2.0
                    * Vec3::new(twist_q.x, twist_q.y, twist_q.z)
                        .dot(axis_local)
                        .atan2(twist_q.w);
                if signed_twist < min_twist_rad || signed_twist > max_twist_rad {
                    let clamped_t = signed_twist.clamp(min_twist_rad, max_twist_rad);
                    twist_q = Quat::from_axis_angle(axis_local, clamped_t);
                    b.angular_velocity *= 0.6;
                }
                b.orientation = (a.orientation * (swing_q * twist_q)).normalize();
            }
        }
    }
}

/// Jolt Physics Nonlinear Gauss-Seidel (`NGS`) split-impulse position solver (`PHY-002`, `PHY-004`):
/// resolves contact penetration directly on `(position, orientation)` using lever-arm angular
/// effective mass without injecting energy into rigid-body velocities.
pub(crate) fn solve_6dof_position_ngs(
    m: &ContactManifold,
    already_resolved: &mut f32,
    a: &mut RigidBodyState,
    b: &mut RigidBodyState,
    baumgarte: f32,
) {
    let inv_mass_sum = a.inv_mass + b.inv_mass;
    if inv_mass_sum <= 0.0 {
        return;
    }
    let slop = 0.004;
    let remaining_pen = (m.penetration - *already_resolved - slop).max(0.0);
    if remaining_pen <= 0.0 {
        return;
    }
    let pt = m.contact_point;
    let r_a = pt - a.position;
    let r_b = pt - b.position;
    let i_a = world_inv_inertia_tensor(
        a.orientation,
        a.locked_axes.filter_angular(a.inv_inertia_local),
    );
    let i_b = world_inv_inertia_tensor(
        b.orientation,
        b.locked_axes.filter_angular(b.inv_inertia_local),
    );
    let use_angular = m.point_count >= 2;
    let ang_n = if use_angular {
        let ra_cn = r_a.cross(m.normal);
        let rb_cn = r_b.cross(m.normal);
        (i_a.mul_vec3(ra_cn).cross(r_a).dot(m.normal)
            + i_b.mul_vec3(rb_cn).cross(r_b).dot(m.normal))
            * 0.25
    } else {
        0.0
    };
    let eff_mass = (inv_mass_sum + ang_n).max(1e-6);
    let step_corr = remaining_pen * baumgarte;
    let lambda = step_corr / eff_mass;
    let impulse = m.normal * lambda;
    *already_resolved += lambda * inv_mass_sum;

    a.position -= a.locked_axes.filter_linear(impulse * a.inv_mass);
    b.position += b.locked_axes.filter_linear(impulse * b.inv_mass);

    if use_angular {
        let rot_a = a
            .locked_axes
            .filter_angular(-i_a.mul_vec3(r_a.cross(impulse)) * 0.15);
        let rot_b = b
            .locked_axes
            .filter_angular(i_b.mul_vec3(r_b.cross(impulse)) * 0.15);
        a.orientation = integrate_orientation(a.orientation, rot_a, 1.0);
        b.orientation = integrate_orientation(b.orientation, rot_b, 1.0);
    }
}
