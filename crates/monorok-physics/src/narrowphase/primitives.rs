//! Analytic primitive-vs-primitive narrowphase solvers (`Sphere`/`OBB`/`Cylinder`/`Capsule`)
//! and 15-axis Separating Axis Theorem (`SAT`) + Sutherland-Hodgman polygon clipping (`PHY-001`, `PHY-004`).

use monorok_core::{Quat, Vec3};

use super::{closest_points_segment_segment, NarrowphaseManifold};
pub(super) fn collide_sphere_obb(
    sphere_pos: Vec3,
    radius: f32,
    box_pos: Vec3,
    box_rot: Quat,
    ext: Vec3,
) -> Option<NarrowphaseManifold> {
    let inv_r = box_rot.conjugate();
    let local_s = inv_r * (sphere_pos - box_pos);
    let clamped = Vec3::new(
        crate::safe_clamp(local_s.x, -ext.x, ext.x),
        crate::safe_clamp(local_s.y, -ext.y, ext.y),
        crate::safe_clamp(local_s.z, -ext.z, ext.z),
    );
    let diff = local_s - clamped;
    let dist_sq = diff.length_sq();
    if dist_sq > radius * radius {
        return None;
    }
    if dist_sq > 1e-8 {
        let dist = dist_sq.sqrt();
        // Normal points from A (sphere) toward B (box): `-diff / dist` in local space.
        let world_n = (box_rot * (-diff / dist)).normalize_or_zero();
        let world_pt = box_pos + box_rot * clamped;
        Some(NarrowphaseManifold::single(
            world_n,
            radius - dist,
            world_pt,
        ))
    } else {
        // Sphere center is strictly inside OBB: pick shallowest face!
        let dx = ext.x - local_s.x.abs();
        let dy = ext.y - local_s.y.abs();
        let dz = ext.z - local_s.z.abs();
        let (local_out, pen) = if dx <= dy && dx <= dz {
            (Vec3::new(local_s.x.signum(), 0.0, 0.0), dx + radius)
        } else if dy <= dx && dy <= dz {
            (Vec3::new(0.0, local_s.y.signum(), 0.0), dy + radius)
        } else {
            (Vec3::new(0.0, 0.0, local_s.z.signum()), dz + radius)
        };
        let world_n = (box_rot * (-local_out)).normalize_or_zero();
        Some(NarrowphaseManifold::single(world_n, pen, sphere_pos))
    }
}

pub(super) fn collide_sphere_cylinder(
    sphere_pos: Vec3,
    sphere_r: f32,
    cyl_pos: Vec3,
    cyl_rot: Quat,
    cyl_hh: f32,
    cyl_r: f32,
) -> Option<NarrowphaseManifold> {
    let inv_r = cyl_rot.conjugate();
    let ls = inv_r * (sphere_pos - cyl_pos);
    let radial = ls.x.hypot(ls.z);
    let (cx, cz) = if radial > cyl_r && radial > 1e-8 {
        let s = cyl_r / radial;
        (ls.x * s, ls.z * s)
    } else {
        (ls.x, ls.z)
    };
    let cy = crate::safe_clamp(ls.y, -cyl_hh, cyl_hh);
    let clamped = Vec3::new(cx, cy, cz);
    let diff = ls - clamped;
    let dist_sq = diff.length_sq();
    if dist_sq > sphere_r * sphere_r {
        return None;
    }
    if dist_sq > 1e-8 {
        let dist = dist_sq.sqrt();
        // Normal points from A (sphere) toward B (cylinder): `-diff / dist` in cylinder local space.
        let world_n = (cyl_rot * (-diff / dist)).normalize_or_zero();
        let world_pt = cyl_pos + cyl_rot * clamped;
        Some(NarrowphaseManifold::single(
            world_n,
            sphere_r - dist,
            world_pt,
        ))
    } else {
        // Sphere center strictly inside cylinder: push out along shallower of radial side vs flat cap!
        let d_side = cyl_r - radial;
        let d_cap = cyl_hh - ls.y.abs();
        let (local_out, pen) = if d_cap <= d_side {
            let sy = if ls.y >= 0.0 { 1.0 } else { -1.0 };
            (Vec3::new(0.0, sy, 0.0), d_cap + sphere_r)
        } else if radial > 1e-6 {
            (
                Vec3::new(ls.x / radial, 0.0, ls.z / radial),
                d_side + sphere_r,
            )
        } else {
            (Vec3::X, d_side + sphere_r)
        };
        let world_n = (cyl_rot * (-local_out)).normalize_or_zero();
        Some(NarrowphaseManifold::single(world_n, pen, sphere_pos))
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn collide_capsule_cylinder(
    cap_pos: Vec3,
    cap_rot: Quat,
    cap_hh: f32,
    cap_r: f32,
    cyl_pos: Vec3,
    cyl_rot: Quat,
    cyl_hh: f32,
    cyl_r: f32,
) -> Option<NarrowphaseManifold> {
    let up_a = cap_rot * Vec3::Y;
    let up_b = cyl_rot * Vec3::Y;
    let (ca, _) = closest_points_segment_segment(
        cap_pos - up_a * cap_hh,
        cap_pos + up_a * cap_hh,
        cyl_pos - up_b * cyl_hh,
        cyl_pos + up_b * cyl_hh,
    );
    // Also check bottom & top hemisphere centers so standing flat on a cylinder cap uses exact bottom sphere!
    let mut best: Option<NarrowphaseManifold> = None;
    for cand in [ca, cap_pos - up_a * cap_hh, cap_pos + up_a * cap_hh] {
        if let Some(m) = collide_sphere_cylinder(cand, cap_r, cyl_pos, cyl_rot, cyl_hh, cyl_r) {
            if best.is_none_or(|b| m.penetrations[0] > b.penetrations[0]) {
                best = Some(m);
            }
        }
    }
    best
}

#[derive(Clone, Copy)]
pub(super) struct StackPoly<const N: usize> {
    pub(super) pts: [Vec3; N],
    pub(super) len: usize,
}

impl<const N: usize> StackPoly<N> {
    pub(super) const fn new() -> Self {
        Self {
            pts: [Vec3::ZERO; N],
            len: 0,
        }
    }

    #[inline]
    pub(super) fn push(&mut self, p: Vec3) {
        if self.len < N {
            self.pts[self.len] = p;
            self.len += 1;
        }
    }

    #[inline]
    pub(super) fn as_slice(&self) -> &[Vec3] {
        &self.pts[..self.len]
    }
}

pub(super) fn clip_polygon_against_plane_stack<const N: usize>(
    poly: &StackPoly<N>,
    plane_n: Vec3,
    plane_d: f32,
) -> StackPoly<N> {
    let mut out = StackPoly::new();
    if poly.len == 0 {
        return out;
    }
    let mut prev = poly.pts[poly.len - 1];
    let mut prev_dist = plane_n.dot(prev) - plane_d;
    for &curr in poly.as_slice() {
        let curr_dist = plane_n.dot(curr) - plane_d;
        if (prev_dist <= 0.0 && curr_dist > 0.0) || (prev_dist > 0.0 && curr_dist <= 0.0) {
            let denom = prev_dist - curr_dist;
            if denom.abs() > 1e-8 {
                let t = prev_dist / denom;
                out.push(prev + (curr - prev) * t);
            }
        }
        if curr_dist <= 0.0 {
            out.push(curr);
        }
        prev = curr;
        prev_dist = curr_dist;
    }
    out
}

#[allow(clippy::too_many_lines)]
pub(super) fn collide_obb_obb(
    pos_a: Vec3,
    rot_a: Quat,
    ext_a: Vec3,
    pos_b: Vec3,
    rot_b: Quat,
    ext_b: Vec3,
) -> Option<NarrowphaseManifold> {
    if !crate::vec3_is_finite(pos_a)
        || !crate::vec3_is_finite(pos_b)
        || !crate::vec3_is_finite(ext_a)
        || !crate::vec3_is_finite(ext_b)
        || !crate::quat_is_finite(rot_a)
        || !crate::quat_is_finite(rot_b)
    {
        return None;
    }
    let axes_a = [rot_a * Vec3::X, rot_a * Vec3::Y, rot_a * Vec3::Z];
    let axes_b = [rot_b * Vec3::X, rot_b * Vec3::Y, rot_b * Vec3::Z];
    let ext_arr_a = [ext_a.x, ext_a.y, ext_a.z];
    let ext_arr_b = [ext_b.x, ext_b.y, ext_b.z];
    let t_world = pos_b - pos_a;

    let project_radius = |axes: &[Vec3; 3], exts: &[f32; 3], axis: Vec3| -> f32 {
        axes[0].dot(axis).abs() * exts[0]
            + axes[1].dot(axis).abs() * exts[1]
            + axes[2].dot(axis).abs() * exts[2]
    };

    let mut min_pen = f32::INFINITY;
    let mut best_axis = Vec3::Y;
    let mut best_code = 0usize; // 0..3 = A face, 3..6 = B face, 6..15 = edge-edge

    // 1. Test 3 face axes of A + 3 face axes of B (prefer face contacts slightly over edge noise).
    for (idx, &candidate) in axes_a.iter().chain(axes_b.iter()).enumerate() {
        let axis = if candidate.dot(t_world) < 0.0 {
            -candidate
        } else {
            candidate
        };
        let ra = project_radius(&axes_a, &ext_arr_a, axis);
        let rb = project_radius(&axes_b, &ext_arr_b, axis);
        let sep = t_world.dot(axis).abs();
        let pen = ra + rb - sep;
        if !pen.is_finite() || pen <= 0.0 {
            return None;
        }
        if pen < min_pen {
            min_pen = pen;
            best_axis = axis;
            best_code = idx;
        }
    }

    // 2. Test 9 edge-cross-edge axes `A_i × B_j`.
    for (i, &aa) in axes_a.iter().enumerate() {
        for (j, &bb) in axes_b.iter().enumerate() {
            let cross = aa.cross(bb);
            let len = cross.length();
            if len < 1e-4 {
                continue;
            }
            let mut axis = cross / len;
            if axis.dot(t_world) < 0.0 {
                axis = -axis;
            }
            let ra = project_radius(&axes_a, &ext_arr_a, axis);
            let rb = project_radius(&axes_b, &ext_arr_b, axis);
            let sep = t_world.dot(axis).abs();
            let pen = ra + rb - sep;
            if !pen.is_finite() || pen <= 0.0 {
                return None;
            }
            // Bias slightly toward face axes (`* 0.98 - 0.002`) for stable flat box stacking!
            if pen * 1.02 + 0.002 < min_pen {
                min_pen = pen;
                best_axis = axis;
                best_code = 6 + i * 3 + j;
            }
        }
    }

    if !min_pen.is_finite() {
        return None;
    }

    if best_code >= 6 {
        // Edge-edge contact: locate the exact closest points between the two supporting edge
        // segments `(edge_a on A, edge_b on B)` instead of taking `.signum()` of `~0.0`.
        let edge_a = (best_code - 6) / 3;
        let edge_b = (best_code - 6) % 3;
        let mut mid_a = pos_a;
        let mut mid_b = pos_b;
        for k in 0..3 {
            if k != edge_a {
                let s = if axes_a[k].dot(best_axis) >= 0.0 {
                    ext_arr_a[k]
                } else {
                    -ext_arr_a[k]
                };
                mid_a += axes_a[k] * s;
            }
            if k != edge_b {
                let s = if axes_b[k].dot(best_axis) >= 0.0 {
                    -ext_arr_b[k]
                } else {
                    ext_arr_b[k]
                };
                mid_b += axes_b[k] * s;
            }
        }
        let a0 = mid_a - axes_a[edge_a] * ext_arr_a[edge_a];
        let a1 = mid_a + axes_a[edge_a] * ext_arr_a[edge_a];
        let b0 = mid_b - axes_b[edge_b] * ext_arr_b[edge_b];
        let b1 = mid_b + axes_b[edge_b] * ext_arr_b[edge_b];
        let (ca, cb) = closest_points_segment_segment(a0, a1, b0, b1);
        return Some(NarrowphaseManifold::single(
            best_axis,
            min_pen,
            ca.lerp(cb, 0.5),
        ));
    }

    // Face contact: Sutherland-Hodgman clip incident quad against 4 side planes of reference face!
    let a_is_ref = best_code < 3;
    let (ref_pos, ref_axes, ref_ext, inc_pos, inc_axes, inc_ext, ref_n, ref_face_idx) = if a_is_ref
    {
        (
            pos_a, axes_a, ext_arr_a, pos_b, axes_b, ext_arr_b, best_axis, best_code,
        )
    } else {
        (
            pos_b,
            axes_b,
            ext_arr_b,
            pos_a,
            axes_a,
            ext_arr_a,
            -best_axis,
            best_code - 3,
        )
    };

    // Find most anti-parallel face on incident OBB (`min dot(inc_face_n, ref_n)`).
    let mut inc_idx = 0usize;
    let mut min_dot = f32::INFINITY;
    let mut inc_sign = 1.0_f32;
    for (k, &ia) in inc_axes.iter().enumerate() {
        for s in [-1.0_f32, 1.0_f32] {
            let d = (ia * s).dot(ref_n);
            if d < min_dot {
                min_dot = d;
                inc_idx = k;
                inc_sign = s;
            }
        }
    }
    let iu = (inc_idx + 1) % 3;
    let iv = (inc_idx + 2) % 3;
    let inc_center = inc_pos + inc_axes[inc_idx] * (inc_sign * inc_ext[inc_idx]);
    let u_vec = inc_axes[iu] * inc_ext[iu];
    let v_vec = inc_axes[iv] * inc_ext[iv];
    let mut poly: StackPoly<16> = StackPoly::new();
    poly.push(inc_center - u_vec - v_vec);
    poly.push(inc_center + u_vec - v_vec);
    poly.push(inc_center + u_vec + v_vec);
    poly.push(inc_center - u_vec + v_vec);

    let ru = (ref_face_idx + 1) % 3;
    let rv = (ref_face_idx + 2) % 3;
    let ref_face_center = ref_pos + ref_n * ref_ext[ref_face_idx];
    for &(side_n, half_len) in &[
        (ref_axes[ru], ref_ext[ru]),
        (-ref_axes[ru], ref_ext[ru]),
        (ref_axes[rv], ref_ext[rv]),
        (-ref_axes[rv], ref_ext[rv]),
    ] {
        let plane_d = side_n.dot(ref_face_center) + half_len;
        poly = clip_polygon_against_plane_stack(&poly, side_n, plane_d);
        if poly.len == 0 {
            break;
        }
    }

    let mut valid_pts = [(Vec3::ZERO, 0.0_f32); 16];
    let mut valid_len = 0usize;
    let ref_plane_d = ref_n.dot(ref_face_center);
    for &p in poly.as_slice() {
        let depth = ref_plane_d - ref_n.dot(p);
        if depth > -0.005 && valid_len < 16 {
            let clamped_d = depth.max(1e-4);
            valid_pts[valid_len] = (p + ref_n * (clamped_d * 0.5), clamped_d);
            valid_len += 1;
        }
    }

    let mut pts = [Vec3::ZERO; 4];
    let mut pens = [0.0_f32; 4];
    let mut count = 0usize;
    if valid_len <= 4 {
        for &(pt, pen) in &valid_pts[..valid_len] {
            pts[count] = pt;
            pens[count] = pen;
            count += 1;
        }
    } else {
        // Select up to 4 extremal support corners across the 4 tangent diagonals `(±ru ± rv)`.
        let u_ax = ref_axes[ru];
        let v_ax = ref_axes[rv];
        let dirs = [u_ax + v_ax, u_ax - v_ax, -u_ax - v_ax, -u_ax + v_ax];
        let mut chosen = [usize::MAX; 4];
        for dir in dirs {
            if let Some((best_i, _)) = valid_pts[..valid_len]
                .iter()
                .enumerate()
                .filter(|(i, _)| !chosen[..count].contains(i))
                .max_by(|(_, a), (_, b)| a.0.dot(dir).total_cmp(&b.0.dot(dir)))
            {
                chosen[count] = best_i;
                pts[count] = valid_pts[best_i].0;
                pens[count] = valid_pts[best_i].1;
                count += 1;
            }
        }
    }

    if count == 0 {
        Some(NarrowphaseManifold::single(
            best_axis,
            min_pen,
            pos_a.lerp(pos_b, 0.5),
        ))
    } else {
        Some(NarrowphaseManifold {
            normal: best_axis,
            points: pts,
            penetrations: pens,
            point_count: count,
        })
    }
}
