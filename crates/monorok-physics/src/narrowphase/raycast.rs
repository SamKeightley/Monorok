//! Oriented primitive, GJK support, `Compound`, `TriMesh`, and `HeightField` raycasting (`PHY-006`).

use monorok_core::{Quat, Vec3};

use crate::bvh::{HeightFieldCollider, TriMeshCollider};
use crate::{Aabb, ColliderShape};

use super::ConvexHullCollider;
/// Computes the closest point to the origin on the convex simplex `pts[..len]` (1..=4 vertices)
/// and prunes vertices that do not contribute to the closest Voronoi feature (Christer Ericson §5.1).
#[allow(clippy::too_many_lines)]
fn reduce_closest_simplex(s_pts: &mut [Vec3; 4], len: &mut usize, x: Vec3) -> Vec3 {
    match *len {
        0 => Vec3::ZERO,
        1 => x - s_pts[0],
        2 => {
            let a = x - s_pts[0];
            let b = x - s_pts[1];
            let ab = b - a;
            let denom = ab.dot(ab);
            if denom <= 1e-12 {
                *len = 1;
                return a;
            }
            let t = (-a.dot(ab) / denom).clamp(0.0, 1.0);
            if t <= 0.0 {
                *len = 1;
                a
            } else if t >= 1.0 {
                s_pts[0] = s_pts[1];
                *len = 1;
                b
            } else {
                a + ab * t
            }
        }
        3 => {
            let a = x - s_pts[0];
            let b = x - s_pts[1];
            let c = x - s_pts[2];
            let (cp, feat) =
                crate::bvh::closest_point_on_triangle_with_feature(Vec3::ZERO, a, b, c);
            match feat {
                0b101 => {
                    *len = 1;
                }
                0b011 => {
                    s_pts[0] = s_pts[1];
                    *len = 1;
                }
                0b110 => {
                    s_pts[0] = s_pts[2];
                    *len = 1;
                }
                0b001 => {
                    *len = 2;
                }
                0b010 => {
                    s_pts[0] = s_pts[1];
                    s_pts[1] = s_pts[2];
                    *len = 2;
                }
                0b100 => {
                    s_pts[1] = s_pts[2];
                    *len = 2;
                }
                _ => {}
            }
            cp
        }
        _ => {
            let a = x - s_pts[0];
            let b = x - s_pts[1];
            let c = x - s_pts[2];
            let d = x - s_pts[3];
            let faces = [
                ([0usize, 1, 2], 3usize),
                ([0, 2, 3], 1),
                ([0, 3, 1], 2),
                ([1, 3, 2], 0),
            ];
            let vs = [a, b, c, d];
            let mut best_d_sq = f32::INFINITY;
            let mut best_pt = Vec3::ZERO;
            let mut best_face: Option<[usize; 3]> = None;
            let mut outside_any = false;
            for (fi, opp) in faces {
                let (p0, p1, p2) = (vs[fi[0]], vs[fi[1]], vs[fi[2]]);
                let mut n = (p1 - p0).cross(p2 - p0);
                if n.dot(vs[opp] - p0) > 0.0 {
                    n = -n;
                }
                // Origin is outside face `fi` if `n.dot(-p0) > 0`.
                if n.dot(-p0) > 0.0 {
                    outside_any = true;
                    let cp = crate::bvh::closest_point_on_triangle(Vec3::ZERO, p0, p1, p2);
                    let d_sq = cp.length_sq();
                    if d_sq < best_d_sq {
                        best_d_sq = d_sq;
                        best_pt = cp;
                        best_face = Some(fi);
                    }
                }
            }
            if !outside_any {
                return Vec3::ZERO;
            }
            if let Some(fi) = best_face {
                let keep = [s_pts[fi[0]], s_pts[fi[1]], s_pts[fi[2]]];
                s_pts[0] = keep[0];
                s_pts[1] = keep[1];
                s_pts[2] = keep[2];
                *len = 3;
                return reduce_closest_simplex(s_pts, len, x);
            }
            best_pt
        }
    }
}

/// Zero-allocation van den Bergen GJK raycast against any convex support function `support(dir)`
/// returning `(hit_distance, outward_normal)` in `[0.0, max_t]`.
#[must_use]
pub(crate) fn cast_ray_gjk_support<F: Fn(Vec3) -> Vec3>(
    origin: Vec3,
    dir: Vec3,
    max_t: f32,
    support: F,
    initial_pt: Vec3,
) -> Option<(f32, Vec3)> {
    if !crate::vec3_is_finite(origin)
        || !crate::vec3_is_finite(dir)
        || max_t.is_nan()
        || max_t < 0.0
        || dir.length_sq() < 1e-12
    {
        return None;
    }
    let mut lambda = 0.0_f32;
    let mut x = origin;
    let mut n = Vec3::ZERO;
    let mut s_pts = [Vec3::ZERO; 4];
    let mut s_len = 0usize;
    let mut v = x - initial_pt;

    for _ in 0..32 {
        let v_sq = v.length_sq();
        if v_sq <= 1e-10 {
            let out_n = if n == Vec3::ZERO {
                -dir.normalize_or_zero()
            } else {
                n
            };
            if lambda <= 1e-7 {
                // Origin started inside the convex shape: return hit at 0.0 only if ray goes inward.
                return (out_n.dot(dir) < -1e-5).then_some((0.0, out_n));
            }
            return Some((lambda, out_n));
        }
        let p = support(v);
        let w = x - p;
        let vw = v.dot(w);
        if vw > 0.0 {
            let vr = v.dot(dir);
            if vr >= -1e-10 {
                return None;
            }
            lambda -= vw / vr;
            if !lambda.is_finite() || lambda > max_t {
                return None;
            }
            x = origin + dir * lambda;
            n = v.normalize_or_zero();
            s_len = 0;
        } else if s_len > 0
            && s_pts[..s_len]
                .iter()
                .any(|&sp| (sp - p).length_sq() < 1e-10)
        {
            // Support vertex already in simplex without advancing `lambda`: ray misses!
            return None;
        }
        if s_len < 4 {
            s_pts[s_len] = p;
            s_len += 1;
        }
        v = reduce_closest_simplex(&mut s_pts, &mut s_len, x);
    }

    if v.length_sq() <= 1e-6 && (0.0..=max_t).contains(&lambda) && n != Vec3::ZERO {
        Some((lambda, n))
    } else {
        None
    }
}

/// Exact oriented raycast against any [`ColliderShape`] (`PHY-001`, `PHY-006`).
#[must_use]
#[allow(clippy::too_many_arguments)]
#[allow(clippy::too_many_lines)]
pub fn cast_ray_oriented_shape(
    origin: Vec3,
    dir: Vec3,
    max_t: f32,
    shape: ColliderShape,
    pos: Vec3,
    rot: Quat,
    hulls: &[ConvexHullCollider],
    trimeshes: &[TriMeshCollider],
    heightfields: &[HeightFieldCollider],
) -> Option<(f32, Vec3)> {
    if !crate::vec3_is_finite(origin)
        || !crate::vec3_is_finite(dir)
        || !crate::vec3_is_finite(pos)
        || !crate::quat_is_finite(rot)
        || max_t.is_nan()
        || max_t < 0.0
    {
        return None;
    }
    match shape {
        ColliderShape::Sphere { radius } => {
            let a = dir.dot(dir);
            if a < 1e-12 || !radius.is_finite() || radius < 0.0 {
                return None;
            }
            let oc = origin - pos;
            let b = oc.dot(dir);
            let c = oc.dot(oc) - radius * radius;
            if c < 0.0 {
                // Origin starts inside the sphere: allow outward rays, block inward rays at `t = 0`.
                let out_n = if oc.length_sq() > 1e-10 {
                    oc.normalize_or_zero()
                } else {
                    -dir.normalize_or_zero()
                };
                return (out_n.dot(dir) < -1e-5).then_some((0.0, out_n));
            }
            let disc = b * b - a * c;
            if disc < 0.0 {
                return None;
            }
            let t = (-b - disc.sqrt()) / a;
            (0.0..=max_t)
                .contains(&t)
                .then(|| (t, ((origin + dir * t) - pos).normalize_or_zero()))
        }
        ColliderShape::Box { half_extents } => {
            let inv_r = rot.conjugate();
            let local_o = inv_r * (origin - pos);
            let local_d = inv_r * dir;
            let local_box = Aabb::from_center_extents(Vec3::ZERO, half_extents);
            local_box
                .cast_ray(local_o, local_d, max_t)
                .map(|(t, local_n)| (t, (rot * local_n).normalize_or_zero()))
        }
        ColliderShape::Capsule {
            half_height,
            radius,
        } => cast_ray_capsule(origin, dir, max_t, pos, rot, half_height, radius),
        ColliderShape::Cylinder {
            half_height,
            radius,
        } => cast_ray_cylinder(origin, dir, max_t, pos, rot, half_height, radius),
        ColliderShape::Compound { .. } => None,
        ColliderShape::ConvexHull { hull_id } => {
            let hull = hulls.get(hull_id as usize)?;
            if hull.points.is_empty() {
                return None;
            }
            let inv_r = rot.conjugate();
            let local_o = inv_r * (origin - pos);
            let local_d = inv_r * dir;
            let bounds = hull.local_bounds();
            if !bounds.contains_point(local_o) && bounds.cast_ray(local_o, local_d, max_t).is_none()
            {
                return None;
            }
            cast_ray_gjk_support(
                local_o,
                local_d,
                max_t,
                |d| hull.support_world(Vec3::ZERO, Quat::IDENTITY, d),
                hull.points[0],
            )
            .map(|(t, ln)| (t, (rot * ln).normalize_or_zero()))
        }
        ColliderShape::TriMesh { mesh_id } => {
            let mesh = trimeshes.get(mesh_id as usize)?;
            let inv_r = rot.conjugate();
            let local_o = inv_r * (origin - pos);
            let local_d = inv_r * dir;
            mesh.cast_ray_local(local_o, local_d, max_t)
                .map(|(t, ln)| (t, (rot * ln).normalize_or_zero()))
        }
        ColliderShape::HeightField { field_id } => {
            if dir.length_sq() < 1e-12 {
                return None;
            }
            let hf = heightfields.get(field_id as usize)?;
            let inv_r = rot.conjugate();
            let local_o = inv_r * (origin - pos);
            let local_d = inv_r * dir;
            let bounds = hf.local_bounds();
            let mut t_enter = 0.0_f32;
            let mut t_exit = max_t;
            for (o, d, b_min, b_max) in [
                (local_o.x, local_d.x, bounds.min.x, bounds.max.x),
                (local_o.y, local_d.y, bounds.min.y, bounds.max.y),
                (local_o.z, local_d.z, bounds.min.z, bounds.max.z),
            ] {
                if d.abs() < 1e-7 {
                    if o < b_min || o > b_max {
                        return None;
                    }
                } else {
                    let inv_d = 1.0 / d;
                    let mut t1 = (b_min - o) * inv_d;
                    let mut t2 = (b_max - o) * inv_d;
                    if t1 > t2 {
                        std::mem::swap(&mut t1, &mut t2);
                    }
                    t_enter = t_enter.max(t1);
                    t_exit = t_exit.min(t2);
                    if t_enter > t_exit {
                        return None;
                    }
                }
            }
            if !t_enter.is_finite() || !t_exit.is_finite() || t_enter > t_exit {
                return None;
            }
            let max_hf_ray_steps: usize = 65_536;
            let span = (t_exit - t_enter).max(0.0);
            let base_step = (hf.cell_size * 0.5).max(0.05);
            let step = base_step.max(span / (max_hf_ray_steps as f32));
            let num_steps = ((span / step).ceil() as usize).min(max_hf_ray_steps);
            for step_idx in 0..=num_steps {
                let t = (t_enter + (step_idx as f32) * step).min(t_exit);
                let p = local_o + local_d * t;
                if let Some((h, n)) = hf.sample_height_and_normal(p.x, p.z) {
                    if p.y <= h {
                        let hit_t = if step_idx == 0 {
                            t
                        } else {
                            (t - step * 0.5).max(t_enter)
                        };
                        return Some((hit_t, (rot * n).normalize_or_zero()));
                    }
                }
            }
            None
        }
    }
}

fn cast_ray_capsule(
    origin: Vec3,
    dir: Vec3,
    max_t: f32,
    pos: Vec3,
    rot: Quat,
    half_height: f32,
    radius: f32,
) -> Option<(f32, Vec3)> {
    let inv_r = rot.conjugate();
    let ro = inv_r * (origin - pos);
    let rd = inv_r * dir;
    let mut best: Option<(f32, Vec3)> = None;

    // 1. Infinite cylinder along local Y clamped to `[-half_height, +half_height]`.
    let spine_pt = Vec3::new(0.0, crate::safe_clamp(ro.y, -half_height, half_height), 0.0);
    let spine_diff = ro - spine_pt;
    if spine_diff.length_sq() < radius * radius {
        let ln = if spine_diff.length_sq() > 1e-10 {
            spine_diff.normalize_or_zero()
        } else {
            Vec3::Y
        };
        return (ln.dot(rd) < -1e-5).then(|| (0.0, (rot * ln).normalize_or_zero()));
    }
    let a = rd.x * rd.x + rd.z * rd.z;
    let b = ro.x * rd.x + ro.z * rd.z;
    let c = ro.x * ro.x + ro.z * ro.z - radius * radius;
    if a > 1e-8 {
        let disc = b * b - a * c;
        if disc >= 0.0 {
            let t = (-b - disc.sqrt()) / a;
            if (0.0..=max_t).contains(&t) {
                let hit = ro + rd * t;
                if hit.y.abs() <= half_height {
                    let ln = Vec3::new(hit.x, 0.0, hit.z).normalize_or_zero();
                    best = Some((t, (rot * ln).normalize_or_zero()));
                }
            }
        }
    }
    // 2. Top & bottom hemispherical caps.
    for cap_y in [-half_height, half_height] {
        let center = Vec3::new(0.0, cap_y, 0.0);
        let oc = ro - center;
        let sb = oc.dot(rd);
        let sc = oc.dot(oc) - radius * radius;
        let disc = sb * sb - sc;
        if disc >= 0.0 {
            let t = -sb - disc.sqrt();
            if (0.0..=max_t).contains(&t) && best.is_none_or(|(bt, _)| t < bt) {
                let ln = (ro + rd * t - center).normalize_or_zero();
                best = Some((t, (rot * ln).normalize_or_zero()));
            }
        }
    }
    best
}

fn cast_ray_cylinder(
    origin: Vec3,
    dir: Vec3,
    max_t: f32,
    pos: Vec3,
    rot: Quat,
    half_height: f32,
    radius: f32,
) -> Option<(f32, Vec3)> {
    let inv_r = rot.conjugate();
    let ro = inv_r * (origin - pos);
    let rd = inv_r * dir;
    let mut best: Option<(f32, Vec3)> = None;

    let a = rd.x * rd.x + rd.z * rd.z;
    let b = ro.x * rd.x + ro.z * rd.z;
    let radial_sq = ro.x * ro.x + ro.z * ro.z;
    let c = radial_sq - radius * radius;
    if c < 0.0 && ro.y.abs() < half_height {
        // Ray origin starts strictly inside cylinder: allow separating rays outward, block inward!
        let radial = radial_sq.sqrt();
        let d_side = radius - radial;
        let d_cap = half_height - ro.y.abs();
        let ln = if d_cap <= d_side {
            Vec3::new(0.0, if ro.y >= 0.0 { 1.0 } else { -1.0 }, 0.0)
        } else if radial > 1e-6 {
            Vec3::new(ro.x / radial, 0.0, ro.z / radial)
        } else {
            Vec3::X
        };
        return (ln.dot(rd) < -1e-5).then(|| (0.0, (rot * ln).normalize_or_zero()));
    }
    if a > 1e-8 {
        let disc = b * b - a * c;
        if disc >= 0.0 {
            let t = (-b - disc.sqrt()) / a;
            if (0.0..=max_t).contains(&t) {
                let hit = ro + rd * t;
                if hit.y.abs() <= half_height {
                    let ln = Vec3::new(hit.x, 0.0, hit.z).normalize_or_zero();
                    best = Some((t, (rot * ln).normalize_or_zero()));
                }
            }
        }
    }
    if rd.y.abs() > 1e-7 {
        for (cap_y, cap_n) in [(-half_height, Vec3::NEG_Y), (half_height, Vec3::Y)] {
            if rd.dot(cap_n) >= 0.0 {
                continue;
            }
            let t = (cap_y - ro.y) / rd.y;
            if (0.0..=max_t).contains(&t) && best.is_none_or(|(bt, _)| t < bt) {
                let hit = ro + rd * t;
                if hit.x * hit.x + hit.z * hit.z <= radius * radius {
                    best = Some((t, (rot * cap_n).normalize_or_zero()));
                }
            }
        }
    }
    best
}
