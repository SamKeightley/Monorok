//! Gilbert-Johnson-Keerthi (`GJK`) intersection and Expanding Polytope Algorithm (`EPA`)
//! with face-clipped persistent contact manifold construction (`PHY-004`).

use monorok_core::Vec3;

use super::primitives::{clip_polygon_against_plane_stack, StackPoly};
use super::NarrowphaseManifold;
/// Builds up to 4 persistent face-clipped contact points around an EPA separating normal `best_n`
/// (`A -> B`) by probing tilted support directions in the `(t1, t2)` tangent plane (`PHY-004`).
#[allow(clippy::too_many_lines)]
fn build_clipped_epa_manifold<FA, FB>(
    support_a: &FA,
    support_b: &FB,
    best_n: Vec3,
    best_dist: f32,
    fallback_pt: Vec3,
) -> NarrowphaseManifold
where
    FA: Fn(Vec3) -> Vec3,
    FB: Fn(Vec3) -> Vec3,
{
    let ref_axis = if best_n.x.abs() < 0.9 {
        Vec3::X
    } else {
        Vec3::Y
    };
    let t1 = best_n.cross(ref_axis).normalize_or_zero();
    let t2 = best_n.cross(t1).normalize_or_zero();
    let tilt = 0.035_f32;
    let offsets = [
        (t1 + t2) * tilt,
        (t1 - t2) * tilt,
        (-t1 - t2) * tilt,
        (-t1 + t2) * tilt,
    ];

    let mut ref_pts = [Vec3::ZERO; 4];
    let mut inc_poly: StackPoly<16> = StackPoly::new();
    for (k, &off) in offsets.iter().enumerate() {
        ref_pts[k] = support_a(best_n + off);
        let cand_b = support_b(-best_n + off);
        if inc_poly
            .as_slice()
            .iter()
            .all(|&existing| (existing - cand_b).length_sq() > 1e-5)
        {
            inc_poly.push(cand_b);
        }
    }
    if inc_poly.len < 2 {
        return NarrowphaseManifold::single(best_n, best_dist.max(1e-4), fallback_pt);
    }

    // Clip incident support polygon against the tangent-plane bounding slab of `A`'s support face.
    let mut min_u = f32::INFINITY;
    let mut max_u = f32::NEG_INFINITY;
    let mut min_v = f32::INFINITY;
    let mut max_v = f32::NEG_INFINITY;
    let mut ref_plane_d = f32::NEG_INFINITY;
    for &rp in &ref_pts {
        let u = rp.dot(t1);
        let v = rp.dot(t2);
        min_u = min_u.min(u);
        max_u = max_u.max(u);
        min_v = min_v.min(v);
        max_v = max_v.max(v);
        ref_plane_d = ref_plane_d.max(rp.dot(best_n));
    }

    if (max_u - min_u) > 1e-3 && (max_v - min_v) > 1e-3 && inc_poly.len >= 3 {
        for &(side_n, plane_d) in &[
            (t1, max_u + 1e-3),
            (-t1, -min_u + 1e-3),
            (t2, max_v + 1e-3),
            (-t2, -min_v + 1e-3),
        ] {
            inc_poly = clip_polygon_against_plane_stack(&inc_poly, side_n, plane_d);
            if inc_poly.len == 0 {
                break;
            }
        }
    }

    let mut pts = [Vec3::ZERO; 4];
    let mut pens = [0.0_f32; 4];
    let mut count = 0usize;
    let dirs = [t1 + t2, t1 - t2, -t1 - t2, -t1 + t2];
    let mut valid = [(Vec3::ZERO, 0.0_f32); 16];
    let mut valid_len = 0usize;
    for &p in inc_poly.as_slice() {
        let depth = ref_plane_d - best_n.dot(p);
        if depth > -0.01 && valid_len < 16 {
            let pen = crate::safe_clamp(depth, 1e-4, best_dist.max(1e-4) * 1.5 + 0.01);
            let cp = p + best_n * (pen * 0.5);
            if valid[..valid_len]
                .iter()
                .all(|&(vp, _)| (vp - cp).length_sq() > 2.5e-5)
            {
                valid[valid_len] = (cp, pen);
                valid_len += 1;
            }
        }
    }

    if valid_len <= 4 {
        for &(cp, pen) in &valid[..valid_len] {
            pts[count] = cp;
            pens[count] = pen;
            count += 1;
        }
    } else {
        let mut chosen = [usize::MAX; 4];
        for dir in dirs {
            if let Some((bi, _)) = valid[..valid_len]
                .iter()
                .enumerate()
                .filter(|(i, _)| !chosen[..count].contains(i))
                .max_by(|(_, a), (_, b)| a.0.dot(dir).total_cmp(&b.0.dot(dir)))
            {
                chosen[count] = bi;
                pts[count] = valid[bi].0;
                pens[count] = valid[bi].1;
                count += 1;
            }
        }
    }

    if count == 0 {
        NarrowphaseManifold::single(best_n, best_dist.max(1e-4), fallback_pt)
    } else {
        NarrowphaseManifold {
            normal: best_n,
            points: pts,
            penetrations: pens,
            point_count: count,
        }
    }
}

#[derive(Clone, Copy)]
struct GjkSimplex {
    pts: [(Vec3, Vec3, Vec3); 4],
    len: usize,
}

impl GjkSimplex {
    const fn new() -> Self {
        Self {
            pts: [(Vec3::ZERO, Vec3::ZERO, Vec3::ZERO); 4],
            len: 0,
        }
    }

    #[inline]
    fn push(&mut self, v: (Vec3, Vec3, Vec3)) {
        if self.len < 4 {
            self.pts[self.len] = v;
            self.len += 1;
        }
    }

    #[inline]
    fn remove(&mut self, idx: usize) {
        if idx < self.len {
            let mut i = idx;
            while i + 1 < self.len {
                self.pts[i] = self.pts[i + 1];
                i += 1;
            }
            self.len -= 1;
        }
    }

    #[inline]
    fn swap(&mut self, i: usize, j: usize) {
        self.pts.swap(i, j);
    }
}

/// Clean-room zero-allocation GJK + EPA convex collision solver returning up to 4 clipped face
/// contacts (`PHY-001`, `PHY-004`). Returns `None` on separated or degenerate non-finite geometry.
#[allow(clippy::too_many_lines)]
pub(crate) fn collide_gjk_epa<FA, FB>(
    support_a: FA,
    support_b: FB,
    initial_dir: Vec3,
) -> Option<NarrowphaseManifold>
where
    FA: Fn(Vec3) -> Vec3,
    FB: Fn(Vec3) -> Vec3,
{
    let minkowski = |d: Vec3| -> (Vec3, Vec3, Vec3) {
        let sa = support_a(d);
        let sb = support_b(-d);
        (sa - sb, sa, sb)
    };

    let mut dir = if initial_dir.length_sq() > 1e-8 {
        initial_dir.normalize_or_zero()
    } else {
        Vec3::X
    };
    let mut simplex = GjkSimplex::new();
    let p0 = minkowski(dir);
    simplex.push(p0);
    dir = -p0.0;

    let mut hit = false;
    for _ in 0..28 {
        if dir.length_sq() < 1e-10 {
            hit = true;
            break;
        }
        let next_pt = minkowski(dir);
        if next_pt.0.dot(dir) < 0.0 {
            return None;
        }
        simplex.push(next_pt);
        if update_gjk_simplex(&mut simplex, &mut dir) {
            hit = true;
            break;
        }
    }
    if !hit {
        return None;
    }

    // Pad degenerate (<4 vertex) simplex into a valid tetrahedron for EPA expansion.
    for axis in [
        Vec3::X,
        Vec3::NEG_X,
        Vec3::Y,
        Vec3::NEG_Y,
        Vec3::Z,
        Vec3::NEG_Z,
    ] {
        if simplex.len >= 4 {
            break;
        }
        let cand = minkowski(axis);
        if simplex.pts[..simplex.len]
            .iter()
            .all(|s| (s.0 - cand.0).length_sq() > 1e-6)
        {
            simplex.push(cand);
        }
    }
    if simplex.len < 4 {
        let fallback_n = initial_dir.normalize_or_zero();
        // Only accept <4 simplex when it has nonzero extent (reject collapsed zero-volume hulls).
        if fallback_n == Vec3::ZERO || simplex.len < 2 {
            return None;
        }
        let pt = simplex.pts[0].1.lerp(simplex.pts[0].2, 0.5);
        return Some(NarrowphaseManifold::single(fallback_n, 0.02, pt));
    }

    // Stack-allocated EPA polytope expansion (up to 24 iterations, 0 heap allocations).
    let mut verts = [(Vec3::ZERO, Vec3::ZERO, Vec3::ZERO); 32];
    verts[..4].copy_from_slice(&simplex.pts);
    let mut vert_len = 4usize;

    let mut faces = [[0usize; 3]; 96];
    faces[0] = [0, 1, 2];
    faces[1] = [0, 3, 1];
    faces[2] = [0, 2, 3];
    faces[3] = [1, 3, 2];
    let mut face_len = 4usize;

    let centroid = (verts[0].0 + verts[1].0 + verts[2].0 + verts[3].0) * 0.25;
    for f in &mut faces[..face_len] {
        let n = (verts[f[1]].0 - verts[f[0]].0).cross(verts[f[2]].0 - verts[f[0]].0);
        if n.dot(verts[f[0]].0 - centroid) < 0.0 {
            f.swap(1, 2);
        }
    }

    let mut last_valid: Option<(Vec3, f32, Vec3)> = None;
    let mut horizon = [(0usize, 0usize); 64];

    for _ in 0..24 {
        let mut best_f = 0usize;
        let mut best_dist = f32::INFINITY;
        let mut best_n = Vec3::ZERO;
        for (fi, f) in faces[..face_len].iter().enumerate() {
            let (a, b, c) = (verts[f[0]].0, verts[f[1]].0, verts[f[2]].0);
            let n = (b - a).cross(c - a).normalize_or_zero();
            if n == Vec3::ZERO {
                continue;
            }
            let raw_d = n.dot(a);
            // Reject inverted faces (`raw_d < -1e-5`) instead of clamping them to `0.0`, which
            // would falsely select an inward-pointing normal as the closest face!
            if !raw_d.is_finite() || raw_d < -1e-5 {
                continue;
            }
            let d = raw_d.max(0.0);
            if d < best_dist {
                best_dist = d;
                best_f = fi;
                best_n = n;
            }
        }
        if !best_dist.is_finite() || best_n == Vec3::ZERO {
            return last_valid
                .map(|(n, d, pt)| build_clipped_epa_manifold(&support_a, &support_b, n, d, pt));
        }
        let sup = minkowski(best_n);
        let d_new = sup.0.dot(best_n);
        if !d_new.is_finite() {
            return last_valid
                .map(|(n, d, pt)| build_clipped_epa_manifold(&support_a, &support_b, n, d, pt));
        }
        let f = faces[best_f];
        let ca = (verts[f[0]].1 + verts[f[1]].1 + verts[f[2]].1) / 3.0;
        let cb = (verts[f[0]].2 + verts[f[1]].2 + verts[f[2]].2) / 3.0;
        let fallback_pt = ca.lerp(cb, 0.5);
        last_valid = Some((best_n, best_dist.max(1e-4), fallback_pt));

        if d_new - best_dist < 1e-3 || face_len > 64 || vert_len >= verts.len() {
            return Some(build_clipped_epa_manifold(
                &support_a,
                &support_b,
                best_n,
                best_dist.max(1e-4),
                fallback_pt,
            ));
        }

        // Compute horizon edges first without mutating `faces` so any capacity overflow exits
        // cleanly using `last_valid` instead of leaving a hole in the polytope.
        let mut horizon_len = 0usize;
        let mut keep_count = 0usize;
        let mut overflow = false;
        for &cf in &faces[..face_len] {
            let (a, b, c) = (verts[cf[0]].0, verts[cf[1]].0, verts[cf[2]].0);
            let n = (b - a).cross(c - a);
            if n.dot(sup.0 - a) > 0.0 {
                for &(e0, e1) in &[(cf[0], cf[1]), (cf[1], cf[2]), (cf[2], cf[0])] {
                    if let Some(pos) = horizon[..horizon_len]
                        .iter()
                        .position(|&(h0, h1)| h0 == e1 && h1 == e0)
                    {
                        horizon_len -= 1;
                        horizon[pos] = horizon[horizon_len];
                    } else if horizon_len < horizon.len() {
                        horizon[horizon_len] = (e0, e1);
                        horizon_len += 1;
                    } else {
                        overflow = true;
                        break;
                    }
                }
                if overflow {
                    break;
                }
            } else {
                keep_count += 1;
            }
        }
        if overflow || horizon_len == 0 || keep_count + horizon_len > faces.len() {
            break;
        }
        let mut write_f = 0usize;
        for read_f in 0..face_len {
            let cf = faces[read_f];
            let (a, b, c) = (verts[cf[0]].0, verts[cf[1]].0, verts[cf[2]].0);
            let n = (b - a).cross(c - a);
            if n.dot(sup.0 - a) <= 0.0 {
                faces[write_f] = cf;
                write_f += 1;
            }
        }
        face_len = write_f;
        let new_idx = vert_len;
        verts[vert_len] = sup;
        vert_len += 1;
        for &(e0, e1) in &horizon[..horizon_len] {
            let mut nf = [e0, e1, new_idx];
            let (a, b, c) = (verts[nf[0]].0, verts[nf[1]].0, verts[nf[2]].0);
            let n = (b - a).cross(c - a);
            if n.dot(a - centroid) < 0.0 {
                nf.swap(1, 2);
            }
            faces[face_len] = nf;
            face_len += 1;
        }
        if face_len == 0 {
            break;
        }
    }

    last_valid.map(|(n, d, pt)| build_clipped_epa_manifold(&support_a, &support_b, n, d, pt))
}

fn update_gjk_simplex(simplex: &mut GjkSimplex, dir: &mut Vec3) -> bool {
    match simplex.len {
        2 => {
            let a = simplex.pts[1].0;
            let b = simplex.pts[0].0;
            let ab = b - a;
            let ao = -a;
            if ab.dot(ao) > 0.0 {
                *dir = ab.cross(ao).cross(ab);
                if dir.length_sq() < 1e-10 {
                    *dir = Vec3::new(-ab.y, ab.x, 0.0);
                    if dir.length_sq() < 1e-10 {
                        *dir = Vec3::Z;
                    }
                }
            } else {
                simplex.remove(0);
                *dir = ao;
            }
            false
        }
        3 => {
            let a = simplex.pts[2].0;
            let b = simplex.pts[1].0;
            let c = simplex.pts[0].0;
            let ab = b - a;
            let ac = c - a;
            let abc = ab.cross(ac);
            let ao = -a;
            if abc.cross(ac).dot(ao) > 0.0 {
                if ac.dot(ao) > 0.0 {
                    simplex.remove(1);
                    return update_gjk_simplex(simplex, dir);
                }
                simplex.remove(0);
                return update_gjk_simplex(simplex, dir);
            }
            if ab.cross(abc).dot(ao) > 0.0 {
                simplex.remove(0);
                return update_gjk_simplex(simplex, dir);
            }
            if abc.dot(ao) > 0.0 {
                *dir = abc;
            } else {
                simplex.swap(0, 1);
                *dir = -abc;
            }
            false
        }
        4 => {
            let a0 = simplex.pts[3].0;
            let b0 = simplex.pts[2].0;
            let c0 = simplex.pts[1].0;
            let d0 = simplex.pts[0].0;
            // Ensure outward right-handed tetrahedron winding before face Voronoi checks.
            if (b0 - a0).cross(c0 - a0).dot(d0 - a0) > 0.0 {
                simplex.swap(0, 1);
            }
            let a = simplex.pts[3].0;
            let b = simplex.pts[2].0;
            let c = simplex.pts[1].0;
            let d = simplex.pts[0].0;
            let ao = -a;
            let abc = (b - a).cross(c - a);
            let acd = (c - a).cross(d - a);
            let adb = (d - a).cross(b - a);
            if abc.dot(ao) > 0.0 {
                simplex.remove(0);
                return update_gjk_simplex(simplex, dir);
            }
            if acd.dot(ao) > 0.0 {
                simplex.remove(2);
                return update_gjk_simplex(simplex, dir);
            }
            if adb.dot(ao) > 0.0 {
                let a_val = simplex.pts[3];
                let b_val = simplex.pts[2];
                let d_val = simplex.pts[0];
                simplex.pts[0] = b_val;
                simplex.pts[1] = d_val;
                simplex.pts[2] = a_val;
                simplex.len = 3;
                return update_gjk_simplex(simplex, dir);
            }
            true
        }
        _ => false,
    }
}
