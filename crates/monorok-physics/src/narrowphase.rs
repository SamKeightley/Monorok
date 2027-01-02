//! True 3D oriented narrowphase collision detection & raycasting (`PHY-001`, `PHY-004`, `PHY-006`):
//! - 15-axis Separating Axis Theorem (`SAT`) + Sutherland-Hodgman polygon clipping generating up to
//!   4-point contact manifolds for rotated `OBB vs OBB`.
//! - Exact segment-to-segment `Capsule` & `Sphere vs OBB` intersections.
//! - Gilbert-Johnson-Keerthi (`GJK`) + Expanding Polytope Algorithm (`EPA`) for `ConvexHull`s.
//! - Oriented `OBB`, `Capsule`, `ConvexHull`, `TriMesh`, and `HeightField` raycasts.

use monorok_core::{Quat, Vec3, Vec3x8};

use crate::bvh::{HeightFieldCollider, TriMeshCollider};
use crate::{Aabb, ColliderShape};

/// Child primitive inside a [`CompoundCollider`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CompoundSubShape {
    pub local_position: Vec3,
    pub local_rotation: Quat,
    pub shape: ColliderShape,
}

/// Multi-part composite rigid-body collider (`Freeport-7` spacecraft hulls, tables, L-brackets)
/// computing exact world AABBs, per-child raycasts, and multi-child narrowphase contacts (`PHY-001`).
#[derive(Clone, Debug)]
pub struct CompoundCollider {
    pub children: Vec<CompoundSubShape>,
    bounds: Aabb,
    bounding_radius: f32,
    ccd_core_radius: f32,
}

impl CompoundCollider {
    #[must_use]
    pub fn new(children: Vec<CompoundSubShape>) -> Self {
        Self::new_with_hulls(children, &[])
    }

    #[must_use]
    pub fn new_with_hulls(children: Vec<CompoundSubShape>, hulls: &[ConvexHullCollider]) -> Self {
        if children.is_empty() {
            return Self {
                children,
                bounds: Aabb::from_center_extents(Vec3::ZERO, Vec3::splat(0.25)),
                bounding_radius: 0.25,
                ccd_core_radius: 0.25,
            };
        }
        let mut bounds: Option<Aabb> = None;
        let mut max_radius = 0.0_f32;
        let mut min_core = f32::INFINITY;
        for child in &children {
            let cb = compute_world_aabb(
                child.shape,
                child.local_position,
                child.local_rotation,
                hulls,
                &[],
                &[],
            );
            bounds = Some(bounds.map_or(cb, |acc| acc.union(cb)));
            let child_r = match child.shape {
                ColliderShape::ConvexHull { hull_id } => hulls
                    .get(hull_id as usize)
                    .map_or(0.5, ConvexHullCollider::bounding_radius),
                s => s.bounding_radius(),
            };
            max_radius = max_radius.max(child.local_position.length() + child_r);
            let child_core = match child.shape {
                ColliderShape::ConvexHull { hull_id } => hulls
                    .get(hull_id as usize)
                    .map_or(0.25, ConvexHullCollider::ccd_core_radius),
                s => s.ccd_core_radius(),
            };
            min_core = min_core.min(child_core);
        }
        let final_bounds =
            bounds.unwrap_or_else(|| Aabb::from_center_extents(Vec3::ZERO, Vec3::splat(0.25)));
        let ccd_core_radius = if min_core.is_finite() {
            min_core.max(0.05)
        } else {
            0.25
        };
        Self {
            children,
            bounds: final_bounds,
            bounding_radius: max_radius.max(0.05),
            ccd_core_radius,
        }
    }

    #[must_use]
    pub const fn local_bounds(&self) -> Aabb {
        self.bounds
    }

    #[must_use]
    pub const fn bounding_radius(&self) -> f32 {
        self.bounding_radius
    }

    #[must_use]
    pub const fn ccd_core_radius(&self) -> f32 {
        self.ccd_core_radius
    }

    /// Computes principal local inverse inertia `(1/Ix, 1/Iy, 1/Iz)` via the **Parallel Axis Theorem**
    /// (`I_axis += m_child * (r^2 - r_axis^2)`).
    #[must_use]
    pub fn compute_local_inv_inertia(&self, total_inv_mass: f32) -> Vec3 {
        self.compute_local_inv_inertia_with_hulls(total_inv_mass, &[])
    }

    /// Computes principal local inverse inertia `(1/Ix, 1/Iy, 1/Iz)` resolving any child
    /// [`ColliderShape::ConvexHull`] shapes against `hulls`, using volume-weighted child masses,
    /// child `local_rotation` tensor rotation (`R * diag(I_c) * R^T`), and the Parallel Axis Theorem.
    #[must_use]
    pub fn compute_local_inv_inertia_with_hulls(
        &self,
        total_inv_mass: f32,
        hulls: &[ConvexHullCollider],
    ) -> Vec3 {
        if total_inv_mass <= 0.0 || self.children.is_empty() {
            return Vec3::ZERO;
        }
        let child_volume = |shape: ColliderShape| -> f32 {
            let pi = std::f32::consts::PI;
            match shape {
                ColliderShape::Sphere { radius } => {
                    let r = radius.max(1e-3);
                    (4.0 / 3.0) * pi * r * r * r
                }
                ColliderShape::Box { half_extents: h } => {
                    8.0 * h.x.max(1e-3) * h.y.max(1e-3) * h.z.max(1e-3)
                }
                ColliderShape::Capsule {
                    half_height,
                    radius,
                } => {
                    let r = radius.max(1e-3);
                    let hh = half_height.max(0.0);
                    pi * r * r * (2.0 * hh + (4.0 / 3.0) * r)
                }
                ColliderShape::Cylinder {
                    half_height,
                    radius,
                } => {
                    let r = radius.max(1e-3);
                    let hh = half_height.max(1e-3);
                    pi * r * r * 2.0 * hh
                }
                ColliderShape::ConvexHull { hull_id } => {
                    hulls.get(hull_id as usize).map_or(1.0, |h| {
                        let lb = h.local_bounds();
                        let s = (lb.max - lb.min).max(Vec3::splat(1e-3));
                        s.x * s.y * s.z
                    })
                }
                _ => 1e-3,
            }
        };

        let total_mass = 1.0 / total_inv_mass;
        let total_vol: f32 = self.children.iter().map(|c| child_volume(c.shape)).sum();
        let inv_n = 1.0 / (self.children.len() as f32);
        let mut diag_i = Vec3::ZERO;

        for c in &self.children {
            let weight = if total_vol > 1e-12 {
                child_volume(c.shape) / total_vol
            } else {
                inv_n
            };
            let child_mass = (total_mass * weight).max(1e-6);
            let child_inv_m = 1.0 / child_mass;
            let ci_inv = match c.shape {
                ColliderShape::ConvexHull { hull_id } => hulls.get(hull_id as usize).map_or_else(
                    || crate::dynamics6dof::compute_local_inv_inertia(c.shape, child_inv_m),
                    |h| h.compute_local_inv_inertia(child_inv_m),
                ),
                other => crate::dynamics6dof::compute_local_inv_inertia(other, child_inv_m),
            };
            let ci = Vec3::new(
                if ci_inv.x > 0.0 { 1.0 / ci_inv.x } else { 0.0 },
                if ci_inv.y > 0.0 { 1.0 / ci_inv.y } else { 0.0 },
                if ci_inv.z > 0.0 { 1.0 / ci_inv.z } else { 0.0 },
            );
            // Rotate child diagonal inertia tensor `R * diag(ci) * R^T` into compound local frame.
            let rot_m = crate::dynamics6dof::Mat3::from_quat(c.local_rotation);
            let [c0, c1, c2] = rot_m.cols;
            let ci_rot = Vec3::new(
                c0.x * c0.x * ci.x + c1.x * c1.x * ci.y + c2.x * c2.x * ci.z,
                c0.y * c0.y * ci.x + c1.y * c1.y * ci.y + c2.y * c2.y * ci.z,
                c0.z * c0.z * ci.x + c1.z * c1.z * ci.y + c2.z * c2.z * ci.z,
            );
            let p = c.local_position;
            let r2 = p.length_sq();
            diag_i += ci_rot
                + Vec3::new(
                    child_mass * (r2 - p.x * p.x),
                    child_mass * (r2 - p.y * p.y),
                    child_mass * (r2 - p.z * p.z),
                );
        }
        Vec3::new(
            1.0 / diag_i.x.max(1e-5),
            1.0 / diag_i.y.max(1e-5),
            1.0 / diag_i.z.max(1e-5),
        )
    }
}

/// Convex polyhedral point cloud supporting `GJK + EPA` collision with pre-packed 8-wide
/// `Vec3x8` `SoA` vertex chunks for SIMD-vectorized support queries (`PHY-001`).
#[derive(Clone, Debug)]
pub struct ConvexHullCollider {
    pub points: Vec<Vec3>,
    soa_chunks: Vec<Vec3x8>,
    bounds: Aabb,
    bounding_radius: f32,
    ccd_core_radius: f32,
}

impl ConvexHullCollider {
    #[must_use]
    pub fn new(points: Vec<Vec3>) -> Self {
        if points.is_empty() {
            return Self {
                points,
                soa_chunks: Vec::new(),
                bounds: Aabb::from_center_extents(Vec3::ZERO, Vec3::splat(0.25)),
                bounding_radius: 0.25,
                ccd_core_radius: 0.25,
            };
        }
        let mut min = points[0];
        let mut max = points[0];
        let mut max_r_sq = points[0].length_sq();
        for &p in &points[1..] {
            min = min.min(p);
            max = max.max(p);
            max_r_sq = max_r_sq.max(p.length_sq());
        }
        let he = (max - min) * 0.5;
        let ccd_core_radius = he.x.min(he.y).min(he.z).max(0.05);
        let mut soa_chunks = Vec::with_capacity(points.len() / 8);
        for chunk in points.chunks_exact(8) {
            soa_chunks.push(Vec3x8::from_aos(&[
                chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
            ]));
        }
        Self {
            points,
            soa_chunks,
            bounds: Aabb { min, max },
            bounding_radius: max_r_sq.sqrt().max(0.05),
            ccd_core_radius,
        }
    }

    #[must_use]
    pub const fn local_bounds(&self) -> Aabb {
        self.bounds
    }

    #[must_use]
    pub const fn bounding_radius(&self) -> f32 {
        self.bounding_radius
    }

    #[must_use]
    pub const fn ccd_core_radius(&self) -> f32 {
        self.ccd_core_radius
    }

    /// Computes principal local inverse inertia `(1/Ix, 1/Iy, 1/Iz)` from the precomputed local bounds.
    #[must_use]
    pub fn compute_local_inv_inertia(&self, inv_mass: f32) -> Vec3 {
        let he = ((self.bounds.max - self.bounds.min) * 0.5).max(Vec3::splat(0.01));
        crate::dynamics6dof::compute_local_inv_inertia(
            ColliderShape::Box { half_extents: he },
            inv_mass,
        )
    }

    #[must_use]
    pub fn support_world(&self, pos: Vec3, rot: Quat, dir_world: Vec3) -> Vec3 {
        if self.points.is_empty() {
            return pos;
        }
        let local_dir = rot.conjugate() * dir_world;
        let mut best_dot = f32::NEG_INFINITY;
        let mut best_idx = 0usize;

        if !self.soa_chunks.is_empty() {
            let dir8 = Vec3x8::splat(local_dir);
            for (chunk_i, chunk) in self.soa_chunks.iter().enumerate() {
                let dots = chunk.dot(dir8).to_array();
                let base = chunk_i * 8;
                for (lane, &d) in dots.iter().enumerate() {
                    if d > best_dot {
                        best_dot = d;
                        best_idx = base + lane;
                    }
                }
            }
        }
        let tail_start = self.soa_chunks.len() * 8;
        for (off, &pt) in self.points[tail_start..].iter().enumerate() {
            let d = pt.dot(local_dir);
            if d > best_dot {
                best_dot = d;
                best_idx = tail_start + off;
            }
        }
        pos + rot * self.points[best_idx]
    }
}

/// Multi-point contact result (`1..=4` points) oriented from `A` toward `B` (`PHY-004`).
#[derive(Clone, Copy, Debug)]
pub struct NarrowphaseManifold {
    pub normal: Vec3,
    pub points: [Vec3; 4],
    pub penetrations: [f32; 4],
    pub point_count: usize,
}

impl NarrowphaseManifold {
    #[must_use]
    pub const fn single(normal: Vec3, penetration: f32, point: Vec3) -> Self {
        Self {
            normal,
            points: [point, Vec3::ZERO, Vec3::ZERO, Vec3::ZERO],
            penetrations: [penetration, 0.0, 0.0, 0.0],
            point_count: 1,
        }
    }

    #[must_use]
    pub fn flipped(mut self) -> Self {
        self.normal = -self.normal;
        self
    }
}

/// Maximum distinct normal-clustered manifolds emitted per colliding body pair (`GEN-008`).
pub(crate) const MAX_PAIR_MANIFOLDS: usize = 4;

/// Stack-allocated batch of `0..=4` distinct normal-clustered [`NarrowphaseManifold`]s (`GEN-008`).
#[derive(Clone, Copy, Debug)]
pub(crate) struct NarrowphaseManifoldList {
    pub items: [NarrowphaseManifold; MAX_PAIR_MANIFOLDS],
    pub len: usize,
}

impl Default for NarrowphaseManifoldList {
    fn default() -> Self {
        Self::new()
    }
}

impl NarrowphaseManifoldList {
    #[must_use]
    pub(crate) const fn new() -> Self {
        let empty = NarrowphaseManifold {
            normal: Vec3::ZERO,
            points: [Vec3::ZERO; 4],
            penetrations: [0.0; 4],
            point_count: 0,
        };
        Self {
            items: [empty; MAX_PAIR_MANIFOLDS],
            len: 0,
        }
    }

    #[must_use]
    pub(crate) const fn single(m: NarrowphaseManifold) -> Self {
        let mut list = Self::new();
        list.items[0] = m;
        list.len = 1;
        list
    }

    #[must_use]
    pub(crate) fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[must_use]
    pub(crate) fn as_slice(&self) -> &[NarrowphaseManifold] {
        &self.items[..self.len]
    }

    #[must_use]
    pub(crate) fn first(&self) -> Option<NarrowphaseManifold> {
        (self.len > 0).then(|| self.items[0])
    }

    #[must_use]
    pub(crate) fn flipped(mut self) -> Self {
        for m in &mut self.items[..self.len] {
            m.normal = -m.normal;
        }
        self
    }

    pub(crate) fn push_raw(&mut self, m: NarrowphaseManifold) {
        if self.len < MAX_PAIR_MANIFOLDS {
            self.items[self.len] = m;
            self.len += 1;
        }
    }

    /// Merges `m` into an existing cluster whose normal satisfies `dot > 0.90`, or appends `m`
    /// as a distinct manifold (replacing the shallowest cluster if full) so floor+wall corners
    /// keep orthogonal contact normals instead of averaging them into 45°.
    pub(crate) fn push_clustered(&mut self, m: NarrowphaseManifold) {
        if m.point_count == 0 || m.normal == Vec3::ZERO {
            return;
        }
        for existing in &mut self.items[..self.len] {
            if existing.normal.dot(m.normal) > 0.90 {
                for k in 0..m.point_count {
                    let pt = m.points[k];
                    let pen = m.penetrations[k];
                    let dup = (0..existing.point_count)
                        .any(|i| (existing.points[i] - pt).length_sq() < 0.0025);
                    if dup {
                        continue;
                    }
                    if existing.point_count < 4 {
                        let slot = existing.point_count;
                        existing.points[slot] = pt;
                        existing.penetrations[slot] = pen;
                        existing.point_count += 1;
                    } else if let Some((min_idx, &min_pen)) = existing.penetrations[..4]
                        .iter()
                        .enumerate()
                        .min_by(|(_, x), (_, y)| x.total_cmp(y))
                    {
                        if pen > min_pen {
                            existing.points[min_idx] = pt;
                            existing.penetrations[min_idx] = pen;
                        }
                    }
                }
                return;
            }
        }
        if self.len < MAX_PAIR_MANIFOLDS {
            self.items[self.len] = m;
            self.len += 1;
        } else {
            let new_max = m.penetrations[..m.point_count]
                .iter()
                .copied()
                .fold(0.0_f32, f32::max);
            let mut min_i = 0usize;
            let mut min_p = f32::INFINITY;
            for (i, ex) in self.items.iter().enumerate() {
                let p = ex.penetrations[..ex.point_count]
                    .iter()
                    .copied()
                    .fold(0.0_f32, f32::max);
                if p < min_p {
                    min_p = p;
                    min_i = i;
                }
            }
            if new_max > min_p {
                self.items[min_i] = m;
            }
        }
    }
}

/// Computes the exact world-space AABB for any oriented [`ColliderShape`].
#[must_use]
pub fn compute_world_aabb(
    shape: ColliderShape,
    pos: Vec3,
    rot: Quat,
    hulls: &[ConvexHullCollider],
    trimeshes: &[TriMeshCollider],
    heightfields: &[HeightFieldCollider],
) -> Aabb {
    match shape {
        ColliderShape::Sphere { radius } => Aabb::from_center_extents(pos, Vec3::splat(radius)),
        ColliderShape::Box { half_extents } => {
            let ax = (rot * Vec3::X).abs();
            let ay = (rot * Vec3::Y).abs();
            let az = (rot * Vec3::Z).abs();
            let world_ext = ax * half_extents.x + ay * half_extents.y + az * half_extents.z;
            Aabb::from_center_extents(pos, world_ext)
        }
        ColliderShape::Capsule {
            half_height,
            radius,
        } => {
            let up = rot * Vec3::Y;
            let p0 = pos - up * half_height;
            let p1 = pos + up * half_height;
            let r = Vec3::splat(radius);
            Aabb {
                min: p0.min(p1) - r,
                max: p0.max(p1) + r,
            }
        }
        ColliderShape::Cylinder {
            half_height,
            radius,
        } => {
            let u = (rot * Vec3::Y).normalize_or_zero();
            let ext = Vec3::new(
                u.x.abs() * half_height + radius * (1.0 - u.x * u.x).max(0.0).sqrt(),
                u.y.abs() * half_height + radius * (1.0 - u.y * u.y).max(0.0).sqrt(),
                u.z.abs() * half_height + radius * (1.0 - u.z * u.z).max(0.0).sqrt(),
            );
            Aabb::from_center_extents(pos, ext)
        }
        ColliderShape::Compound { .. } => Aabb::from_center_extents(pos, Vec3::splat(1.0)),
        ColliderShape::ConvexHull { hull_id } => {
            let Some(hull) = hulls.get(hull_id as usize) else {
                return Aabb::from_center_extents(pos, Vec3::splat(0.5));
            };
            let lb = hull.local_bounds();
            let local_c = lb.center();
            let local_e = (lb.max - lb.min) * 0.5;
            let ax = (rot * Vec3::X).abs();
            let ay = (rot * Vec3::Y).abs();
            let az = (rot * Vec3::Z).abs();
            Aabb::from_center_extents(
                pos + rot * local_c,
                ax * local_e.x + ay * local_e.y + az * local_e.z,
            )
        }
        ColliderShape::TriMesh { mesh_id } => {
            let Some(mesh) = trimeshes.get(mesh_id as usize) else {
                return Aabb::from_center_extents(pos, Vec3::splat(0.5));
            };
            let lb = mesh.local_bounds();
            let local_c = lb.center();
            let local_e = (lb.max - lb.min) * 0.5;
            let ax = (rot * Vec3::X).abs();
            let ay = (rot * Vec3::Y).abs();
            let az = (rot * Vec3::Z).abs();
            Aabb::from_center_extents(
                pos + rot * local_c,
                ax * local_e.x + ay * local_e.y + az * local_e.z,
            )
        }
        ColliderShape::HeightField { field_id } => {
            let Some(hf) = heightfields.get(field_id as usize) else {
                return Aabb::from_center_extents(pos, Vec3::splat(0.5));
            };
            let lb = hf.local_bounds();
            let local_c = lb.center();
            let local_e = (lb.max - lb.min) * 0.5;
            let ax = (rot * Vec3::X).abs();
            let ay = (rot * Vec3::Y).abs();
            let az = (rot * Vec3::Z).abs();
            Aabb::from_center_extents(
                pos + rot * local_c,
                ax * local_e.x + ay * local_e.y + az * local_e.z,
            )
        }
    }
}

/// Closest points `(c1, c2)` between two 3D line segments `p1..q1` and `p2..q2`.
#[must_use]
pub fn closest_points_segment_segment(p1: Vec3, q1: Vec3, p2: Vec3, q2: Vec3) -> (Vec3, Vec3) {
    let d1 = q1 - p1;
    let d2 = q2 - p2;
    let r = p1 - p2;
    let a = d1.dot(d1);
    let e = d2.dot(d2);
    let f = d2.dot(r);

    let (s, t) = if a <= 1e-8 && e <= 1e-8 {
        (0.0, 0.0)
    } else if a <= 1e-8 {
        (0.0, (f / e).clamp(0.0, 1.0))
    } else {
        let c = d1.dot(r);
        if e <= 1e-8 {
            ((-c / a).clamp(0.0, 1.0), 0.0)
        } else {
            let b = d1.dot(d2);
            let denom = a * e - b * b;
            let mut s_val = if denom == 0.0 {
                0.0
            } else {
                ((b * f - c * e) / denom).clamp(0.0, 1.0)
            };
            let mut t_val = (b * s_val + f) / e;
            if t_val < 0.0 {
                t_val = 0.0;
                s_val = (-c / a).clamp(0.0, 1.0);
            } else if t_val > 1.0 {
                t_val = 1.0;
                s_val = ((b - c) / a).clamp(0.0, 1.0);
            }
            (s_val, t_val)
        }
    };
    (p1 + d1 * s, p2 + d2 * t)
}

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

fn collide_sphere_obb(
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

fn collide_sphere_cylinder(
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
fn collide_capsule_cylinder(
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
struct StackPoly<const N: usize> {
    pts: [Vec3; N],
    len: usize,
}

impl<const N: usize> StackPoly<N> {
    const fn new() -> Self {
        Self {
            pts: [Vec3::ZERO; N],
            len: 0,
        }
    }

    #[inline]
    fn push(&mut self, p: Vec3) {
        if self.len < N {
            self.pts[self.len] = p;
            self.len += 1;
        }
    }

    #[inline]
    fn as_slice(&self) -> &[Vec3] {
        &self.pts[..self.len]
    }
}

fn clip_polygon_against_plane_stack<const N: usize>(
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
fn collide_obb_obb(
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

#[inline]
fn transform_manifold_to_world(
    mut local_m: NarrowphaseManifold,
    pos_a: Vec3,
    rot_a: Quat,
) -> NarrowphaseManifold {
    local_m.normal = (rot_a * local_m.normal).normalize_or_zero();
    for pt in &mut local_m.points[..local_m.point_count] {
        *pt = pos_a + rot_a * *pt;
    }
    local_m
}

pub(crate) fn shape_support_world(
    shape: ColliderShape,
    pos: Vec3,
    rot: Quat,
    dir: Vec3,
    hulls: &[ConvexHullCollider],
) -> Vec3 {
    let d = dir.normalize_or_zero();
    match shape {
        ColliderShape::Sphere { radius } => pos + d * radius,
        ColliderShape::Box { half_extents } => {
            let ld = rot.conjugate() * d;
            let lp = Vec3::new(
                if ld.x >= 0.0 {
                    half_extents.x
                } else {
                    -half_extents.x
                },
                if ld.y >= 0.0 {
                    half_extents.y
                } else {
                    -half_extents.y
                },
                if ld.z >= 0.0 {
                    half_extents.z
                } else {
                    -half_extents.z
                },
            );
            pos + rot * lp
        }
        ColliderShape::Capsule {
            half_height,
            radius,
        } => {
            let up = rot * Vec3::Y;
            let end = if up.dot(d) >= 0.0 {
                pos + up * half_height
            } else {
                pos - up * half_height
            };
            end + d * radius
        }
        ColliderShape::Cylinder {
            half_height,
            radius,
        } => {
            let ld = rot.conjugate() * d;
            let radial_len = (ld.x * ld.x + ld.z * ld.z).sqrt();
            let (lx, lz) = if radial_len > 1e-6 {
                (ld.x / radial_len * radius, ld.z / radial_len * radius)
            } else {
                (0.0, 0.0)
            };
            let ly = if ld.y >= 0.0 {
                half_height
            } else {
                -half_height
            };
            pos + rot * Vec3::new(lx, ly, lz)
        }
        ColliderShape::ConvexHull { hull_id } => hulls
            .get(hull_id as usize)
            .map_or(pos, |h| h.support_world(pos, rot, d)),
        ColliderShape::Compound { .. }
        | ColliderShape::TriMesh { .. }
        | ColliderShape::HeightField { .. } => pos,
    }
}

/// Computes an exact oriented [`NarrowphaseManifold`] (`normal` pointing from `A` toward `B`).
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn collide_oriented_shapes(
    shape_a: ColliderShape,
    pos_a: Vec3,
    rot_a: Quat,
    shape_b: ColliderShape,
    pos_b: Vec3,
    rot_b: Quat,
    hulls: &[ConvexHullCollider],
    trimeshes: &[TriMeshCollider],
    heightfields: &[HeightFieldCollider],
) -> Option<NarrowphaseManifold> {
    collide_oriented_shapes_multi(
        shape_a,
        pos_a,
        rot_a,
        shape_b,
        pos_b,
        rot_b,
        hulls,
        trimeshes,
        heightfields,
    )
    .first()
}

/// Multi-manifold narrowphase returning up to `MAX_PAIR_MANIFOLDS` distinct normal-clustered
/// manifolds (`dot > 0.90`) oriented from `A` toward `B` (`PHY-001`, `PHY-004`).
#[must_use]
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub(crate) fn collide_oriented_shapes_multi(
    shape_a: ColliderShape,
    pos_a: Vec3,
    rot_a: Quat,
    shape_b: ColliderShape,
    pos_b: Vec3,
    rot_b: Quat,
    hulls: &[ConvexHullCollider],
    trimeshes: &[TriMeshCollider],
    heightfields: &[HeightFieldCollider],
) -> NarrowphaseManifoldList {
    let wrap_opt = |opt: Option<NarrowphaseManifold>| {
        opt.map_or_else(
            NarrowphaseManifoldList::new,
            NarrowphaseManifoldList::single,
        )
    };
    match (shape_a, shape_b) {
        (ColliderShape::Sphere { radius: ra }, ColliderShape::Sphere { radius: rb }) => {
            let delta = pos_b - pos_a;
            let dist = delta.length();
            let sum_r = ra + rb;
            wrap_opt((dist < sum_r).then(|| {
                let n = if dist > 1e-6 { delta / dist } else { Vec3::Y };
                NarrowphaseManifold::single(n, sum_r - dist, pos_a + n * ra)
            }))
        }
        (ColliderShape::Sphere { radius }, ColliderShape::Box { half_extents }) => wrap_opt(
            collide_sphere_obb(pos_a, radius, pos_b, rot_b, half_extents),
        ),
        (ColliderShape::Box { half_extents }, ColliderShape::Sphere { radius }) => wrap_opt(
            collide_sphere_obb(pos_b, radius, pos_a, rot_a, half_extents)
                .map(NarrowphaseManifold::flipped),
        ),
        (ColliderShape::Box { half_extents: ea }, ColliderShape::Box { half_extents: eb }) => {
            wrap_opt(collide_obb_obb(pos_a, rot_a, ea, pos_b, rot_b, eb))
        }
        (
            ColliderShape::Capsule {
                half_height: ha,
                radius: ra,
            },
            ColliderShape::Capsule {
                half_height: hb,
                radius: rb,
            },
        ) => {
            let up_a = rot_a * Vec3::Y;
            let up_b = rot_b * Vec3::Y;
            let (ca, cb) = closest_points_segment_segment(
                pos_a - up_a * ha,
                pos_a + up_a * ha,
                pos_b - up_b * hb,
                pos_b + up_b * hb,
            );
            let delta = cb - ca;
            let dist = delta.length();
            let sum_r = ra + rb;
            wrap_opt((dist < sum_r).then(|| {
                let n = if dist > 1e-6 { delta / dist } else { Vec3::Y };
                NarrowphaseManifold::single(n, sum_r - dist, ca + n * ra)
            }))
        }
        (
            ColliderShape::Sphere { radius: ra },
            ColliderShape::Capsule {
                half_height: hb,
                radius: rb,
            },
        ) => {
            let up_b = rot_b * Vec3::Y;
            let (_, cb) =
                closest_points_segment_segment(pos_a, pos_a, pos_b - up_b * hb, pos_b + up_b * hb);
            let delta = cb - pos_a;
            let dist = delta.length();
            let sum_r = ra + rb;
            wrap_opt((dist < sum_r).then(|| {
                let n = if dist > 1e-6 { delta / dist } else { Vec3::Y };
                NarrowphaseManifold::single(n, sum_r - dist, pos_a + n * ra)
            }))
        }
        (
            ColliderShape::Capsule {
                half_height: ha,
                radius: ra,
            },
            ColliderShape::Sphere { .. },
        ) => collide_oriented_shapes_multi(
            shape_b,
            pos_b,
            rot_b,
            ColliderShape::Capsule {
                half_height: ha,
                radius: ra,
            },
            pos_a,
            rot_a,
            hulls,
            trimeshes,
            heightfields,
        )
        .flipped(),
        (
            ColliderShape::Sphere { radius: rs },
            ColliderShape::Cylinder {
                half_height: chh,
                radius: cr,
            },
        ) => wrap_opt(collide_sphere_cylinder(pos_a, rs, pos_b, rot_b, chh, cr)),
        (
            ColliderShape::Cylinder {
                half_height: chh,
                radius: cr,
            },
            ColliderShape::Sphere { radius: rs },
        ) => wrap_opt(
            collide_sphere_cylinder(pos_b, rs, pos_a, rot_a, chh, cr)
                .map(NarrowphaseManifold::flipped),
        ),
        (
            ColliderShape::Capsule {
                half_height: khh,
                radius: kr,
            },
            ColliderShape::Cylinder {
                half_height: chh,
                radius: cr,
            },
        ) => wrap_opt(collide_capsule_cylinder(
            pos_a, rot_a, khh, kr, pos_b, rot_b, chh, cr,
        )),
        (
            ColliderShape::Cylinder {
                half_height: chh,
                radius: cr,
            },
            ColliderShape::Capsule {
                half_height: khh,
                radius: kr,
            },
        ) => wrap_opt(
            collide_capsule_cylinder(pos_b, rot_b, khh, kr, pos_a, rot_a, chh, cr)
                .map(NarrowphaseManifold::flipped),
        ),
        // Static TriMesh vs Sphere / Capsule / Box / Cylinder / ConvexHull (multi-manifold clusters!)
        (ColliderShape::TriMesh { mesh_id }, other) => {
            let Some(mesh) = trimeshes.get(mesh_id as usize) else {
                return NarrowphaseManifoldList::new();
            };
            let inv_r = rot_a.conjugate();
            let local_b = inv_r * (pos_b - pos_a);
            let local_rot = (inv_r * rot_b).normalize();
            let mut local_list = match other {
                ColliderShape::Sphere { radius } => {
                    mesh.collide_sphere_local_multi(local_b, radius)
                }
                ColliderShape::Capsule {
                    half_height,
                    radius,
                } => {
                    let up_local = local_rot * Vec3::Y;
                    let seg_a = local_b - up_local * half_height;
                    let seg_b = local_b + up_local * half_height;
                    mesh.collide_capsule_local_multi(seg_a, seg_b, radius)
                }
                ColliderShape::Box { half_extents } => {
                    mesh.collide_box_local_multi(local_b, local_rot, half_extents)
                }
                ColliderShape::Cylinder { .. } | ColliderShape::ConvexHull { .. } => {
                    let local_aabb = compute_world_aabb(other, local_b, local_rot, hulls, &[], &[]);
                    let mut out = NarrowphaseManifoldList::new();
                    mesh.visit_aabb_triangles(local_aabb, |ti| {
                        let [i0, i1, i2] = mesh.triangles[ti as usize];
                        let (v0, v1, v2) = (
                            mesh.vertices[i0 as usize],
                            mesh.vertices[i1 as usize],
                            mesh.vertices[i2 as usize],
                        );
                        let tri_center = (v0 + v1 + v2) * (1.0 / 3.0);
                        let raw_face_n = (v1 - v0).cross(v2 - v0).normalize_or_zero();
                        if mesh.single_sided
                            && raw_face_n != Vec3::ZERO
                            && (local_b - tri_center).dot(raw_face_n) < -0.5
                        {
                            return;
                        }
                        let tri_support = |d: Vec3| -> Vec3 {
                            let d0 = v0.dot(d);
                            let d1 = v1.dot(d);
                            let d2 = v2.dot(d);
                            if d0 >= d1 && d0 >= d2 {
                                v0
                            } else if d1 >= d2 {
                                v1
                            } else {
                                v2
                            }
                        };
                        if let Some(mut m) = collide_gjk_epa(
                            tri_support,
                            |d| shape_support_world(other, local_b, local_rot, d, hulls),
                            local_b - tri_center,
                        ) {
                            let mut face_n = raw_face_n;
                            if !mesh.single_sided && face_n.dot(local_b - tri_center) < 0.0 {
                                face_n = -face_n;
                            }
                            if mesh.single_sided
                                && face_n != Vec3::ZERO
                                && m.normal.dot(face_n) <= 0.0
                            {
                                m.normal = face_n;
                            }
                            let mask = mesh.active_edge_mask(ti as usize);
                            if mask == 0 && face_n != Vec3::ZERO && m.normal.dot(face_n) < 0.999 {
                                m.normal = face_n;
                            }
                            out.push_clustered(m);
                        }
                    });
                    out
                }
                ColliderShape::Compound { .. }
                | ColliderShape::TriMesh { .. }
                | ColliderShape::HeightField { .. } => NarrowphaseManifoldList::new(),
            };
            for m in &mut local_list.items[..local_list.len] {
                *m = transform_manifold_to_world(*m, pos_a, rot_a);
            }
            local_list
        }
        (other, ColliderShape::TriMesh { mesh_id }) => collide_oriented_shapes_multi(
            ColliderShape::TriMesh { mesh_id },
            pos_b,
            rot_b,
            other,
            pos_a,
            rot_a,
            hulls,
            trimeshes,
            heightfields,
        )
        .flipped(),
        // HeightField vs convex/sphere/box/capsule: respects `rot_a` and projects vertical depth
        // onto the slope surface normal `(h - local_p.y) * n.y`!
        (ColliderShape::HeightField { field_id }, other) => {
            let Some(hf) = heightfields.get(field_id as usize) else {
                return NarrowphaseManifoldList::new();
            };
            let inv_r = rot_a.conjugate();
            let probe_dirs = [
                Vec3::new(-0.04, -1.0, -0.04),
                Vec3::new(0.04, -1.0, -0.04),
                Vec3::new(0.04, -1.0, 0.04),
                Vec3::new(-0.04, -1.0, 0.04),
            ];
            let mut pts = [Vec3::ZERO; 4];
            let mut pens = [0.0_f32; 4];
            let mut avg_n = Vec3::ZERO;
            let mut count = 0usize;
            for pd in probe_dirs {
                let world_pd = (rot_a * pd).normalize_or_zero();
                let low_pt = shape_support_world(other, pos_b, rot_b, world_pd, hulls);
                let local_p = inv_r * (low_pt - pos_a);
                if let Some((h, n)) = hf.sample_height_and_normal(local_p.x, local_p.z) {
                    if local_p.y < h {
                        let pen = (h - local_p.y) * n.y.max(0.0);
                        if pen <= 1e-6 {
                            continue;
                        }
                        let local_cp = Vec3::new(local_p.x, h, local_p.z);
                        let cp = pos_a + rot_a * local_cp;
                        if pts[..count].iter().all(|&ep| (ep - cp).length_sq() > 1e-4) {
                            pts[count] = cp;
                            pens[count] = pen;
                            avg_n += (rot_a * n).normalize_or_zero();
                            count += 1;
                        }
                    }
                }
            }
            wrap_opt((count > 0).then(|| NarrowphaseManifold {
                normal: avg_n.normalize_or_zero(),
                points: pts,
                penetrations: pens,
                point_count: count,
            }))
        }
        (other, ColliderShape::HeightField { field_id }) => collide_oriented_shapes_multi(
            ColliderShape::HeightField { field_id },
            pos_b,
            rot_b,
            other,
            pos_a,
            rot_a,
            hulls,
            trimeshes,
            heightfields,
        )
        .flipped(),
        // General Convex (Capsule vs Box, ConvexHull vs anything): GJK + EPA!
        _ => wrap_opt(collide_gjk_epa(
            |d| shape_support_world(shape_a, pos_a, rot_a, d, hulls),
            |d| shape_support_world(shape_b, pos_b, rot_b, d, hulls),
            pos_b - pos_a,
        )),
    }
}
