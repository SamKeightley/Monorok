//! 6-DOF contact manifold warmstarting, Coulomb friction velocity impulses, and
//! nonlinear Gauss-Seidel (`NGS`) split-impulse position stabilization (`PHY-002`, `PHY-004`).

use monorok_core::{Vec2, Vec3};

use crate::types::{ColliderShape, ContactManifold, RigidBodyState};

#[cfg(test)]
use super::world_inv_inertia_tensor;
use super::{integrate_orientation, Mat3};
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
    let local_n = (body.orientation.conjugate() * normal).normalize_or_zero();
    let ax = local_n.x.abs();
    let ay = local_n.y.abs();
    let az = local_n.z.abs();
    let support_w = if ay >= ax && ay >= az {
        h.x.min(h.z)
    } else if ax >= az {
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

/// Applies cached previous-frame normal and tangential impulses at substep start (`PHY-004`),
/// using precomputed world-space inverse inertia tensors `(i_a, i_b)`.
pub(crate) fn apply_manifold_warmstart(
    m: &ContactManifold,
    a: &mut RigidBodyState,
    b: &mut RigidBodyState,
    i_a: Mat3,
    i_b: Mat3,
) {
    if a.inv_mass + b.inv_mass <= 0.0 {
        return;
    }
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

/// Solves multi-point 6-DOF Sequential Impulses with accumulated normal & 2D Coulomb friction
/// clamping (`PHY-004`), using precomputed world-space inverse inertia tensors `(i_a, i_b)`.
pub(crate) fn solve_6dof_contact_impulse(
    m: &mut ContactManifold,
    a: &mut RigidBodyState,
    b: &mut RigidBodyState,
    i_a: Mat3,
    i_b: Mat3,
) {
    let inv_mass_sum = a.inv_mass + b.inv_mass;
    if inv_mass_sum <= 0.0 {
        return;
    }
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
            new_jt *= max_friction / jt_len;
        }
        let delta_jt = new_jt - old_jt;
        m.tangent_impulses[idx] = new_jt;

        let fric_imp = t1 * delta_jt.x + t2 * delta_jt.y;
        let total_jt_mag = new_jt.length();
        if fric_imp.length_sq() > 1e-16 {
            let arm_a = effective_friction_arm(a, r_a, m.normal, new_jn, total_jt_mag);
            let arm_b = effective_friction_arm(b, r_b, m.normal, new_jn, total_jt_mag);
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

/// Multi-point nonlinear Gauss-Seidel (`NGS`) split-impulse position solver (`PHY-002`, `PHY-004`).
#[cfg(test)]
pub(crate) fn solve_6dof_position_ngs(
    m: &ContactManifold,
    a: &mut RigidBodyState,
    b: &mut RigidBodyState,
    baumgarte: f32,
) {
    let i_a = world_inv_inertia_tensor(
        a.orientation,
        a.locked_axes.filter_angular(a.inv_inertia_local),
    );
    let i_b = world_inv_inertia_tensor(
        b.orientation,
        b.locked_axes.filter_angular(b.inv_inertia_local),
    );
    solve_6dof_position_ngs_with_inertia(m, a, b, i_a, i_b, baumgarte);
}

/// Multi-point nonlinear Gauss-Seidel (`NGS`) split-impulse position solver (`PHY-002`, `PHY-004`)
/// using precomputed world-space inverse inertia tensors `(i_a, i_b)`.
pub(crate) fn solve_6dof_position_ngs_with_inertia(
    m: &ContactManifold,
    a: &mut RigidBodyState,
    b: &mut RigidBodyState,
    i_a: Mat3,
    i_b: Mat3,
    baumgarte: f32,
) {
    let inv_mass_sum = a.inv_mass + b.inv_mass;
    if inv_mass_sum <= 0.0 {
        return;
    }
    let slop = 0.0015;
    let count = usize::from(m.point_count).min(4);
    if count == 0 {
        return;
    }
    let use_angular = m.point_count >= 2;
    let per_pt_gain = ((baumgarte * 1.6) / (count as f32)).clamp(0.24, 0.70);

    for k in 0..count {
        let world_a = a.position + a.orientation * m.local_anchors_a[k];
        let world_b = b.position + b.orientation * m.local_anchors_b[k];
        let live_pen = (world_a - world_b).dot(m.normal);
        let remaining_pen = (live_pen - slop).max(0.0);
        if remaining_pen <= 0.0 {
            continue;
        }
        let pt = (world_a + world_b) * 0.5;
        let r_a = pt - a.position;
        let r_b = pt - b.position;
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
        let step_corr = (remaining_pen * per_pt_gain).min(0.25);
        let lambda = step_corr / eff_mass;
        let impulse = m.normal * lambda;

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
}
