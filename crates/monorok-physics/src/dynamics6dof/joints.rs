//! 6-DOF joint constraint solvers (`Fixed`, `Spherical`, `Revolute`, `Prismatic`, `SwingTwist`,
//! `Distance`): swing-twist decomposition, XPBD velocity impulses, and NGS position projection (`PHY-004`).

use monorok_core::{Quat, Vec3};

use crate::types::RigidBodyState;

use super::{
    integrate_orientation, manifold_tangent_basis, unwrap_continuous_angle, JointConstraint,
    JointLambdaState, JointRestFrame, Mat3,
};
/// removed) around unit `axis_local` into `(swing_q, twist_q, swing_axis_local, swing_angle, signed_twist)`
/// with canonicalized `w >= 0` on both `swing_q` and `twist_q` to prevent `2π` wrap explosions.
#[must_use]
pub(crate) fn decompose_swing_twist(
    q_rel_raw: Quat,
    axis_local: Vec3,
) -> (Quat, Quat, Vec3, f32, f32) {
    let mut q_rel = q_rel_raw.normalize();
    if q_rel.w < 0.0 {
        q_rel = Quat::new(-q_rel.x, -q_rel.y, -q_rel.z, -q_rel.w);
    }
    let q_vec = Vec3::new(q_rel.x, q_rel.y, q_rel.z);
    let proj = axis_local * q_vec.dot(axis_local);
    let mut twist_q = Quat::new(proj.x, proj.y, proj.z, q_rel.w);
    let twist_len = twist_q.dot(twist_q).sqrt();
    twist_q = if twist_len > 1e-6 {
        Quat::new(
            twist_q.x / twist_len,
            twist_q.y / twist_len,
            twist_q.z / twist_len,
            twist_q.w / twist_len,
        )
    } else {
        Quat::IDENTITY
    };
    if twist_q.w < 0.0 {
        twist_q = Quat::new(-twist_q.x, -twist_q.y, -twist_q.z, -twist_q.w);
    }
    let mut swing_q = (q_rel * twist_q.conjugate()).normalize();
    if swing_q.w < 0.0 {
        swing_q = Quat::new(-swing_q.x, -swing_q.y, -swing_q.z, -swing_q.w);
    }
    let swing_vec = Vec3::new(swing_q.x, swing_q.y, swing_q.z);
    let swing_sin = swing_vec.length();
    let swing_axis_local = if swing_sin > 1e-6 {
        swing_vec / swing_sin
    } else {
        Vec3::ZERO
    };
    let swing_angle = 2.0 * swing_sin.atan2(swing_q.w);
    let twist_sin = Vec3::new(twist_q.x, twist_q.y, twist_q.z).dot(axis_local);
    let signed_twist = 2.0 * twist_sin.atan2(twist_q.w);
    (
        swing_q,
        twist_q,
        swing_axis_local,
        swing_angle,
        signed_twist,
    )
}

#[inline]
fn quat_to_rotvec(q_raw: Quat) -> Vec3 {
    let mut q = q_raw.normalize();
    if q.w < 0.0 {
        q = Quat::new(-q.x, -q.y, -q.z, -q.w);
    }
    let v = Vec3::new(q.x, q.y, q.z);
    let sin_half = v.length();
    if sin_half > 1e-6 {
        let angle = 2.0 * sin_half.atan2(q.w);
        (v / sin_half) * angle
    } else {
        v * 2.0
    }
}

/// Applies a 6-DOF velocity-level Jacobian linear + lever-arm impulse (`r × J`) along `dir` at
/// `(world_a, world_b)` with XPBD compliance `alpha_tilde = compliance / dt^2` and accumulated
/// multiplier tracking `lambda_acc` (`PHY-004`, `PHY-007`).
#[inline]
#[allow(clippy::too_many_arguments)]
fn apply_point_axis_xpbd_impulse(
    a: &mut RigidBodyState,
    b: &mut RigidBodyState,
    i_a: Mat3,
    i_b: Mat3,
    world_a: Vec3,
    world_b: Vec3,
    dir: Vec3,
    pos_error: f32,
    compliance: f32,
    baumgarte: f32,
    dt: f32,
    lambda_acc: &mut f32,
    lambda_min: f32,
    lambda_max: f32,
) {
    let r_a = world_a - a.position;
    let r_b = world_b - b.position;
    let va = a.velocity + a.angular_velocity.cross(r_a);
    let vb = b.velocity + b.angular_velocity.cross(r_b);
    let rel_v = (vb - va).dot(dir);

    let ra_cn = r_a.cross(dir);
    let rb_cn = r_b.cross(dir);
    let w_eff = a.inv_mass
        + b.inv_mass
        + i_a.mul_vec3(ra_cn).cross(r_a).dot(dir)
        + i_b.mul_vec3(rb_cn).cross(r_b).dot(dir);
    let alpha_tilde = compliance / (dt * dt).max(1e-8);
    let denom = w_eff + alpha_tilde;
    if denom <= 1e-8 {
        return;
    }
    let bias = (baumgarte / dt.max(1e-5)) * pos_error;
    let raw_delta = -(rel_v + bias + alpha_tilde * *lambda_acc) / denom;
    let new_lambda = crate::safe_clamp(*lambda_acc + raw_delta, lambda_min, lambda_max);
    let delta_lambda = new_lambda - *lambda_acc;
    *lambda_acc = new_lambda;
    if delta_lambda.abs() <= 1e-9 {
        return;
    }
    let imp = dir * delta_lambda;
    if a.inv_mass > 0.0 {
        a.velocity = a.locked_axes.filter_linear(a.velocity - imp * a.inv_mass);
        a.angular_velocity = a
            .locked_axes
            .filter_angular(a.angular_velocity - i_a.mul_vec3(r_a.cross(imp)));
    }
    if b.inv_mass > 0.0 {
        b.velocity = b.locked_axes.filter_linear(b.velocity + imp * b.inv_mass);
        b.angular_velocity = b
            .locked_axes
            .filter_angular(b.angular_velocity + i_b.mul_vec3(r_b.cross(imp)));
    }
}

/// Applies a pure angular Jacobian impulse along `axis` with effective rotational inertia
/// `(n^T (Ia^-1 + Ib^-1) n)^-1` and XPBD multiplier tracking `lambda_acc`.
#[inline]
#[allow(clippy::too_many_arguments)]
fn apply_angular_axis_impulse(
    a: &mut RigidBodyState,
    b: &mut RigidBodyState,
    i_a: Mat3,
    i_b: Mat3,
    axis: Vec3,
    target_rel_vel: f32,
    compliance: f32,
    dt: f32,
    lambda_acc: &mut f32,
    lambda_min: f32,
    lambda_max: f32,
) {
    let w_ang = i_a.mul_vec3(axis).dot(axis) + i_b.mul_vec3(axis).dot(axis);
    let alpha_tilde = compliance / (dt * dt).max(1e-8);
    let denom = w_ang + alpha_tilde;
    if denom <= 1e-8 {
        return;
    }
    let rel_w = (b.angular_velocity - a.angular_velocity).dot(axis);
    let raw_delta = (target_rel_vel - rel_w - alpha_tilde * *lambda_acc) / denom;
    let new_lambda = crate::safe_clamp(*lambda_acc + raw_delta, lambda_min, lambda_max);
    let delta_lambda = new_lambda - *lambda_acc;
    *lambda_acc = new_lambda;
    if delta_lambda.abs() <= 1e-9 {
        return;
    }
    let torque_imp = axis * delta_lambda;
    if a.inv_mass > 0.0 {
        a.angular_velocity = a
            .locked_axes
            .filter_angular(a.angular_velocity - i_a.mul_vec3(torque_imp));
    }
    if b.inv_mass > 0.0 {
        b.angular_velocity = b
            .locked_axes
            .filter_angular(b.angular_velocity + i_b.mul_vec3(torque_imp));
    }
}

#[inline]
fn apply_angular_position_ngs(
    a: &mut RigidBodyState,
    b: &mut RigidBodyState,
    i_a: Mat3,
    i_b: Mat3,
    theta_world: Vec3,
    gain: f32,
) {
    let angle = theta_world.length();
    if angle <= 1e-6 {
        return;
    }
    let axis = theta_world / angle;
    let w_a = if a.inv_mass > 0.0 {
        i_a.mul_vec3(axis).dot(axis)
    } else {
        0.0
    };
    let w_b = if b.inv_mass > 0.0 {
        i_b.mul_vec3(axis).dot(axis)
    } else {
        0.0
    };
    let w_sum = w_a + w_b;
    if w_sum <= 1e-8 {
        return;
    }
    let ang_imp = axis * ((angle * gain) / w_sum);
    if a.inv_mass > 0.0 && w_a > 0.0 {
        let d_a = a.locked_axes.filter_angular(-i_a.mul_vec3(ang_imp));
        a.orientation = integrate_orientation(a.orientation, d_a, 1.0);
    }
    if b.inv_mass > 0.0 && w_b > 0.0 {
        let d_b = b.locked_axes.filter_angular(i_b.mul_vec3(ang_imp));
        b.orientation = integrate_orientation(b.orientation, d_b, 1.0);
    }
}

/// Solves velocity-level 6-DOF Jacobian + `XPBD` impulses for [`JointConstraint`] (`PHY-007`),
/// handling heavy mass ratios (`100:1`) smoothly without velocity energy injection, using
/// precomputed world-space inverse inertia tensors `(i_a, i_b)`.
#[allow(clippy::too_many_lines, clippy::too_many_arguments)]
pub(crate) fn solve_joint_pair(
    joint: &JointConstraint,
    rest: &JointRestFrame,
    lambdas: &mut JointLambdaState,
    a: &mut RigidBodyState,
    b: &mut RigidBodyState,
    i_a: Mat3,
    i_b: Mat3,
    dt: f32,
) {
    if a.inv_mass + b.inv_mass <= 0.0 {
        return;
    }
    let unlim_lo = f32::NEG_INFINITY;
    let unlim_hi = f32::INFINITY;

    match *joint {
        JointConstraint::Fixed {
            local_offset,
            target_rot_offset,
            ..
        } => {
            let world_a = a.position + (a.orientation * local_offset);
            let world_b = b.position;
            let delta = world_b - world_a;
            for (k, (axis, err)) in [(Vec3::X, delta.x), (Vec3::Y, delta.y), (Vec3::Z, delta.z)]
                .into_iter()
                .enumerate()
            {
                apply_point_axis_xpbd_impulse(
                    a,
                    b,
                    i_a,
                    i_b,
                    world_a,
                    world_b,
                    axis,
                    err,
                    0.0,
                    0.35,
                    dt,
                    &mut lambdas.linear[k],
                    unlim_lo,
                    unlim_hi,
                );
            }
            let target_q = (a.orientation * target_rot_offset).normalize();
            let err_vec = quat_to_rotvec(target_q * b.orientation.conjugate());
            for (k, axis) in [Vec3::X, Vec3::Y, Vec3::Z].into_iter().enumerate() {
                let ang_err = err_vec.dot(axis);
                apply_angular_axis_impulse(
                    a,
                    b,
                    i_a,
                    i_b,
                    axis,
                    (ang_err * 0.35) / dt.max(1e-5),
                    0.0,
                    dt,
                    &mut lambdas.angular[k],
                    unlim_lo,
                    unlim_hi,
                );
            }
        }
        JointConstraint::Spherical {
            anchor_a, anchor_b, ..
        } => {
            let world_a = a.position + (a.orientation * anchor_a);
            let world_b = b.position + (b.orientation * anchor_b);
            let delta = world_b - world_a;
            for (k, (axis, err)) in [(Vec3::X, delta.x), (Vec3::Y, delta.y), (Vec3::Z, delta.z)]
                .into_iter()
                .enumerate()
            {
                apply_point_axis_xpbd_impulse(
                    a,
                    b,
                    i_a,
                    i_b,
                    world_a,
                    world_b,
                    axis,
                    err,
                    0.0,
                    0.35,
                    dt,
                    &mut lambdas.linear[k],
                    unlim_lo,
                    unlim_hi,
                );
            }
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
            let delta = world_b - world_a;
            for (k, (axis, err)) in [(Vec3::X, delta.x), (Vec3::Y, delta.y), (Vec3::Z, delta.z)]
                .into_iter()
                .enumerate()
            {
                apply_point_axis_xpbd_impulse(
                    a,
                    b,
                    i_a,
                    i_b,
                    world_a,
                    world_b,
                    axis,
                    err,
                    0.0,
                    0.35,
                    dt,
                    &mut lambdas.linear[k],
                    unlim_lo,
                    unlim_hi,
                );
            }

            let axis_local = twist_axis.normalize_or_zero();
            if axis_local != Vec3::ZERO {
                let q_rel = a.orientation.conjugate() * b.orientation * rest.q_ref.conjugate();
                let (_, _, swing_axis_local, swing_angle, wrapped_twist) =
                    decompose_swing_twist(q_rel, axis_local);
                let signed_twist = unwrap_continuous_angle(rest.continuous_angle, wrapped_twist);
                if swing_angle > max_swing_rad && swing_axis_local != Vec3::ZERO {
                    let swing_axis_w = (a.orientation * swing_axis_local).normalize_or_zero();
                    if swing_axis_w != Vec3::ZERO {
                        let target_w = -((swing_angle - max_swing_rad) * 0.25) / dt.max(1e-5);
                        apply_angular_axis_impulse(
                            a,
                            b,
                            i_a,
                            i_b,
                            swing_axis_w,
                            target_w,
                            0.0,
                            dt,
                            &mut lambdas.angular[0],
                            unlim_lo,
                            0.0,
                        );
                    }
                }
                let twist_axis_w = (a.orientation * axis_local).normalize_or_zero();
                if twist_axis_w != Vec3::ZERO {
                    if signed_twist < min_twist_rad {
                        let target_w = ((min_twist_rad - signed_twist) * 0.25) / dt.max(1e-5);
                        apply_angular_axis_impulse(
                            a,
                            b,
                            i_a,
                            i_b,
                            twist_axis_w,
                            target_w,
                            0.0,
                            dt,
                            &mut lambdas.limit_min,
                            0.0,
                            unlim_hi,
                        );
                    } else if signed_twist > max_twist_rad {
                        let target_w = ((max_twist_rad - signed_twist) * 0.25) / dt.max(1e-5);
                        apply_angular_axis_impulse(
                            a,
                            b,
                            i_a,
                            i_b,
                            twist_axis_w,
                            target_w,
                            0.0,
                            dt,
                            &mut lambdas.limit_max,
                            unlim_lo,
                            0.0,
                        );
                    }
                }
                // Light compliant isotropic joint angular damping along fixed orthogonal world
                // axes so accumulated XPBD lambdas remain sign-stable across solver iterations.
                let damp_compliance = dt / 0.8;
                for (k, damp_axis) in [Vec3::X, Vec3::Y, Vec3::Z].into_iter().enumerate() {
                    apply_angular_axis_impulse(
                        a,
                        b,
                        i_a,
                        i_b,
                        damp_axis,
                        0.0,
                        damp_compliance,
                        dt,
                        &mut lambdas.damping[k],
                        unlim_lo,
                        unlim_hi,
                    );
                }
            }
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
        } => {
            let world_a = a.position + (a.orientation * anchor_a);
            let world_b = b.position + (b.orientation * anchor_b);
            let delta = world_b - world_a;
            for (k, (axis, err)) in [(Vec3::X, delta.x), (Vec3::Y, delta.y), (Vec3::Z, delta.z)]
                .into_iter()
                .enumerate()
            {
                apply_point_axis_xpbd_impulse(
                    a,
                    b,
                    i_a,
                    i_b,
                    world_a,
                    world_b,
                    axis,
                    err,
                    0.0,
                    0.35,
                    dt,
                    &mut lambdas.linear[k],
                    unlim_lo,
                    unlim_hi,
                );
            }
            let axis_local = hinge_axis.normalize_or_zero();
            let axis = (a.orientation * axis_local).normalize_or_zero();
            if axis != Vec3::ZERO {
                let axis_b_w =
                    (b.orientation * (rest.q_ref.conjugate() * axis_local)).normalize_or_zero();
                let align_err = axis_b_w.cross(axis);
                let (t1, t2) = manifold_tangent_basis(axis);
                apply_angular_axis_impulse(
                    a,
                    b,
                    i_a,
                    i_b,
                    t1,
                    (align_err.dot(t1) * 0.30) / dt.max(1e-5),
                    0.0,
                    dt,
                    &mut lambdas.angular[0],
                    unlim_lo,
                    unlim_hi,
                );
                apply_angular_axis_impulse(
                    a,
                    b,
                    i_a,
                    i_b,
                    t2,
                    (align_err.dot(t2) * 0.30) / dt.max(1e-5),
                    0.0,
                    dt,
                    &mut lambdas.angular[1],
                    unlim_lo,
                    unlim_hi,
                );
                if motor_strength > 0.0 {
                    // Velocity motor regularization: `alpha_tilde = compliance / dt^2 = 1 / (motor_strength * dt)`.
                    let motor_compliance = dt / motor_strength.max(1e-3);
                    apply_angular_axis_impulse(
                        a,
                        b,
                        i_a,
                        i_b,
                        axis,
                        motor_target_vel,
                        motor_compliance,
                        dt,
                        &mut lambdas.angular[2],
                        unlim_lo,
                        unlim_hi,
                    );
                }
                let q_rel = a.orientation.conjugate() * b.orientation * rest.q_ref.conjugate();
                let (_, _, _, _, wrapped_twist) = decompose_swing_twist(q_rel, axis_local);
                let twist = unwrap_continuous_angle(rest.continuous_angle, wrapped_twist);
                if twist < min_angle {
                    let target_w = ((min_angle - twist) * 0.35) / dt.max(1e-5);
                    apply_angular_axis_impulse(
                        a,
                        b,
                        i_a,
                        i_b,
                        axis,
                        target_w,
                        0.0,
                        dt,
                        &mut lambdas.limit_min,
                        0.0,
                        unlim_hi,
                    );
                } else if twist > max_angle {
                    let target_w = ((max_angle - twist) * 0.35) / dt.max(1e-5);
                    apply_angular_axis_impulse(
                        a,
                        b,
                        i_a,
                        i_b,
                        axis,
                        target_w,
                        0.0,
                        dt,
                        &mut lambdas.limit_max,
                        unlim_lo,
                        0.0,
                    );
                }
            }
        }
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
            let world_a = a.position + (a.orientation * rest.anchor_a);
            let world_b = b.position + (b.orientation * rest.anchor_b);
            let (t1, t2) = manifold_tangent_basis(axis);
            let delta = world_b - world_a;
            apply_point_axis_xpbd_impulse(
                a,
                b,
                i_a,
                i_b,
                world_a,
                world_b,
                t1,
                delta.dot(t1),
                0.0,
                0.35,
                dt,
                &mut lambdas.linear[0],
                unlim_lo,
                unlim_hi,
            );
            apply_point_axis_xpbd_impulse(
                a,
                b,
                i_a,
                i_b,
                world_a,
                world_b,
                t2,
                delta.dot(t2),
                0.0,
                0.35,
                dt,
                &mut lambdas.linear[1],
                unlim_lo,
                unlim_hi,
            );
            let along = delta.dot(axis);
            if along < min_distance {
                apply_point_axis_xpbd_impulse(
                    a,
                    b,
                    i_a,
                    i_b,
                    world_a,
                    world_b,
                    axis,
                    along - min_distance,
                    0.0,
                    0.35,
                    dt,
                    &mut lambdas.limit_min,
                    0.0,
                    unlim_hi,
                );
            } else if along > max_distance {
                apply_point_axis_xpbd_impulse(
                    a,
                    b,
                    i_a,
                    i_b,
                    world_a,
                    world_b,
                    axis,
                    along - max_distance,
                    0.0,
                    0.35,
                    dt,
                    &mut lambdas.limit_max,
                    unlim_lo,
                    0.0,
                );
            }
            // Lock all 3 rotational DOFs preserving initial relative orientation `rest.q_ref`.
            let target_q = (a.orientation * rest.q_ref).normalize();
            let err_vec = quat_to_rotvec(target_q * b.orientation.conjugate());
            for (k, rot_axis) in [Vec3::X, Vec3::Y, Vec3::Z].into_iter().enumerate() {
                apply_angular_axis_impulse(
                    a,
                    b,
                    i_a,
                    i_b,
                    rot_axis,
                    (err_vec.dot(rot_axis) * 0.35) / dt.max(1e-5),
                    0.0,
                    dt,
                    &mut lambdas.angular[k],
                    unlim_lo,
                    unlim_hi,
                );
            }
        }
        JointConstraint::Distance {
            anchor_a,
            anchor_b,
            min_distance,
            max_distance,
            stiffness,
            ..
        } => {
            let min_raw = if min_distance.is_finite() {
                min_distance.max(0.0)
            } else {
                0.0
            };
            let max_raw = if max_distance.is_finite() {
                max_distance.max(0.0)
            } else {
                f32::INFINITY
            };
            let (lo_d, hi_d) = if min_raw <= max_raw {
                (min_raw, max_raw)
            } else {
                (max_raw, min_raw)
            };
            let world_a = a.position + (a.orientation * anchor_a);
            let world_b = b.position + (b.orientation * anchor_b);
            let delta = world_b - world_a;
            let dist = delta.length();
            let bilateral = hi_d.is_finite() && (hi_d - lo_d).abs() <= 1e-5;
            let n = if dist > 1e-6 {
                delta / dist
            } else if lo_d > 1e-5 {
                // Deterministic fallback separation axis when anchors coincide with `min_distance > 0`.
                Vec3::X
            } else {
                return;
            };
            let s = crate::safe_clamp(stiffness, 0.01, 1.0);
            let compliance = (1.0 - s) * 0.002;
            if bilateral {
                apply_point_axis_xpbd_impulse(
                    a,
                    b,
                    i_a,
                    i_b,
                    world_a,
                    world_b,
                    n,
                    dist - lo_d,
                    compliance,
                    0.45 * s,
                    dt,
                    &mut lambdas.linear[0],
                    unlim_lo,
                    unlim_hi,
                );
            } else if dist < lo_d - 1e-6 {
                apply_point_axis_xpbd_impulse(
                    a,
                    b,
                    i_a,
                    i_b,
                    world_a,
                    world_b,
                    n,
                    dist - lo_d,
                    compliance,
                    0.45 * s,
                    dt,
                    &mut lambdas.limit_min,
                    0.0,
                    unlim_hi,
                );
            } else if dist > hi_d + 1e-6 {
                apply_point_axis_xpbd_impulse(
                    a,
                    b,
                    i_a,
                    i_b,
                    world_a,
                    world_b,
                    n,
                    dist - hi_d,
                    compliance,
                    0.45 * s,
                    dt,
                    &mut lambdas.limit_max,
                    unlim_lo,
                    0.0,
                );
            }
        }
    }
}

/// Split-impulse Nonlinear Gauss-Seidel (`NGS`) positional stabilization for [`JointConstraint`] (`PHY-007`),
/// resolving residual geometric drift on `(position, orientation)` with 6-DOF lever-arm effective mass,
/// using precomputed world-space inverse inertia tensors `(i_a, i_b)`.
#[allow(clippy::too_many_lines)]
pub(crate) fn solve_joint_position_ngs(
    joint: &JointConstraint,
    rest: &JointRestFrame,
    a: &mut RigidBodyState,
    b: &mut RigidBodyState,
    i_a: Mat3,
    i_b: Mat3,
) {
    let inv_sum = a.inv_mass + b.inv_mass;
    if inv_sum <= 0.0 {
        return;
    }

    let project_anchor =
        |a: &mut RigidBodyState, b: &mut RigidBodyState, wa: Vec3, wb: Vec3, gain: f32| {
            let err_vec = wb - wa;
            let len = err_vec.length();
            if len <= 1e-6 {
                return;
            }
            let dir = err_vec / len;
            let ra = wa - a.position;
            let rb = wb - b.position;
            let ra_cn = ra.cross(dir);
            let rb_cn = rb.cross(dir);
            let w_eff = inv_sum
                + i_a.mul_vec3(ra_cn).cross(ra).dot(dir)
                + i_b.mul_vec3(rb_cn).cross(rb).dot(dir);
            if w_eff <= 1e-8 {
                return;
            }
            let imp = dir * ((len * gain) / w_eff);
            if a.inv_mass > 0.0 {
                a.position += a.locked_axes.filter_linear(imp * a.inv_mass);
                let dw = a
                    .locked_axes
                    .filter_angular(i_a.mul_vec3(ra.cross(imp)) * 0.25);
                a.orientation = integrate_orientation(a.orientation, dw, 1.0);
            }
            if b.inv_mass > 0.0 {
                b.position -= b.locked_axes.filter_linear(imp * b.inv_mass);
                let dw = b
                    .locked_axes
                    .filter_angular(-i_b.mul_vec3(rb.cross(imp)) * 0.25);
                b.orientation = integrate_orientation(b.orientation, dw, 1.0);
            }
        };

    match *joint {
        JointConstraint::Fixed {
            local_offset,
            target_rot_offset,
            ..
        } => {
            let wa = a.position + (a.orientation * local_offset);
            project_anchor(a, b, wa, b.position, 0.65);
            let target_b = (a.orientation * target_rot_offset).normalize();
            let theta_world = quat_to_rotvec(target_b * b.orientation.conjugate());
            apply_angular_position_ngs(a, b, i_a, i_b, theta_world, 0.65);
        }
        JointConstraint::Spherical {
            anchor_a, anchor_b, ..
        } => {
            let wa = a.position + (a.orientation * anchor_a);
            let wb = b.position + (b.orientation * anchor_b);
            project_anchor(a, b, wa, wb, 0.65);
        }
        JointConstraint::Revolute {
            anchor_a,
            anchor_b,
            hinge_axis,
            min_angle,
            max_angle,
            ..
        } => {
            let wa = a.position + (a.orientation * anchor_a);
            let wb = b.position + (b.orientation * anchor_b);
            project_anchor(a, b, wa, wb, 0.65);

            let axis_local = hinge_axis.normalize_or_zero();
            if axis_local != Vec3::ZERO {
                let q_rel = (a.orientation.conjugate() * b.orientation * rest.q_ref.conjugate())
                    .normalize();
                let (swing_q, _, _, swing_angle, wrapped_twist) =
                    decompose_swing_twist(q_rel, axis_local);
                let signed_twist = unwrap_continuous_angle(rest.continuous_angle, wrapped_twist);
                let clamped_twist = crate::safe_clamp(signed_twist, min_angle, max_angle);
                let twist_delta = clamped_twist - signed_twist;
                if swing_angle > 1e-5 || twist_delta.abs() > 1e-5 {
                    let q_corr = (Quat::from_axis_angle(axis_local, twist_delta)
                        * swing_q.conjugate())
                    .normalize();
                    let theta_local = quat_to_rotvec(q_corr);
                    let theta_world = a.orientation * theta_local;
                    apply_angular_position_ngs(a, b, i_a, i_b, theta_world, 0.65);
                }
            }
        }
        JointConstraint::Prismatic {
            slider_axis,
            min_distance,
            max_distance,
            ..
        } => {
            let axis = (a.orientation * slider_axis).normalize_or_zero();
            if axis != Vec3::ZERO {
                let wa = a.position + (a.orientation * rest.anchor_a);
                let wb = b.position + (b.orientation * rest.anchor_b);
                let delta = wb - wa;
                let clamped = crate::safe_clamp(delta.dot(axis), min_distance, max_distance);
                let target_wb = wa + axis * clamped;
                project_anchor(a, b, target_wb, wb, 0.65);

                let target_b = (a.orientation * rest.q_ref).normalize();
                let theta_world = quat_to_rotvec(target_b * b.orientation.conjugate());
                apply_angular_position_ngs(a, b, i_a, i_b, theta_world, 0.65);
            }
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
            let wa = a.position + (a.orientation * anchor_a);
            let wb = b.position + (b.orientation * anchor_b);
            project_anchor(a, b, wa, wb, 0.65);

            let axis_local = twist_axis.normalize_or_zero();
            if axis_local != Vec3::ZERO {
                let q_rel = (a.orientation.conjugate() * b.orientation * rest.q_ref.conjugate())
                    .normalize();
                let (swing_q, _, swing_axis_local, swing_angle, wrapped_twist) =
                    decompose_swing_twist(q_rel, axis_local);
                let signed_twist = unwrap_continuous_angle(rest.continuous_angle, wrapped_twist);
                let mut violated = false;
                let swing_target = if max_swing_rad.is_finite()
                    && swing_angle > max_swing_rad.max(0.0)
                    && swing_axis_local != Vec3::ZERO
                {
                    violated = true;
                    Quat::from_axis_angle(swing_axis_local, max_swing_rad.max(0.0))
                } else {
                    swing_q
                };
                let clamped_t = crate::safe_clamp(signed_twist, min_twist_rad, max_twist_rad);
                let twist_delta = clamped_t - signed_twist;
                let twist_corr = if twist_delta.abs() > 1e-5 {
                    violated = true;
                    Quat::from_axis_angle(axis_local, twist_delta)
                } else {
                    Quat::IDENTITY
                };
                if violated {
                    let q_corr = (swing_target * twist_corr * swing_q.conjugate()).normalize();
                    let theta_local = quat_to_rotvec(q_corr);
                    let theta_world = a.orientation * theta_local;
                    apply_angular_position_ngs(a, b, i_a, i_b, theta_world, 0.70);
                }
            }
        }
        JointConstraint::Distance {
            anchor_a,
            anchor_b,
            min_distance,
            max_distance,
            stiffness,
            ..
        } => {
            let min_raw = if min_distance.is_finite() {
                min_distance.max(0.0)
            } else {
                0.0
            };
            let max_raw = if max_distance.is_finite() {
                max_distance.max(0.0)
            } else {
                f32::INFINITY
            };
            let (lo_d, hi_d) = if min_raw <= max_raw {
                (min_raw, max_raw)
            } else {
                (max_raw, min_raw)
            };
            let wa = a.position + (a.orientation * anchor_a);
            let wb = b.position + (b.orientation * anchor_b);
            let delta = wb - wa;
            let dist = delta.length();
            if dist > 1e-6 {
                let target_d = crate::safe_clamp(dist, lo_d, hi_d);
                if (dist - target_d).abs() > 1e-5 {
                    let target_wb = wa + (delta / dist) * target_d;
                    project_anchor(a, b, target_wb, wb, crate::safe_clamp(stiffness, 0.0, 1.0));
                }
            } else if lo_d > 1e-5 {
                let target_wb = wa + Vec3::X * lo_d;
                project_anchor(a, b, target_wb, wb, crate::safe_clamp(stiffness, 0.0, 1.0));
            }
        }
    }
}
