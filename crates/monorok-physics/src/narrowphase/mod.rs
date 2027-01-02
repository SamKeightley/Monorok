//! True 3D oriented narrowphase collision detection & raycasting (`PHY-001`, `PHY-004`, `PHY-006`):
//! - 15-axis Separating Axis Theorem (`SAT`) + Sutherland-Hodgman polygon clipping generating up to
//!   4-point contact manifolds for rotated `OBB vs OBB`.
//! - Exact segment-to-segment `Capsule` & `Sphere vs OBB` intersections.
//! - Gilbert-Johnson-Keerthi (`GJK`) + Expanding Polytope Algorithm (`EPA`) for `ConvexHull`s.
//! - Oriented `OBB`, `Capsule`, `ConvexHull`, `TriMesh`, and `HeightField` raycasts.

mod gjk_epa;
mod primitives;
mod raycast;

pub(crate) use gjk_epa::collide_gjk_epa;
pub(crate) use raycast::cast_ray_gjk_support;
pub use raycast::cast_ray_oriented_shape;

use monorok_core::{Quat, Vec3, Vec3x8};

use crate::bvh::{HeightFieldCollider, TriMeshCollider};
use crate::{Aabb, ColliderShape};

use self::primitives::{
    collide_capsule_cylinder, collide_obb_obb, collide_sphere_cylinder, collide_sphere_obb,
};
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
