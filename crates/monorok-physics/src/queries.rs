//! Filtered BVH-accelerated spatial queries, convex shape casts, point/AABB overlaps,
//! triangle-mesh raycasts, and character capsule depenetration (`PHY-001`, `PHY-006`).

use monorok_core::{Quat, Vec3};

use crate::dynamics6dof::{manifold_tangent_basis, SpatialQueryFilter};
use crate::narrowphase::{cast_ray_gjk_support, cast_ray_oriented_shape, shape_support_world};
use crate::types::{
    ray_intersect_triangle, safe_clamp, Aabb, BodyHandle, ColliderShape, RayHit, RigidBodyState,
};
use crate::PhysicsWorld;

impl PhysicsWorld {
    #[must_use]
    pub fn cast_ray(&self, origin: Vec3, direction: Vec3, max_distance: f32) -> Option<RayHit> {
        self.cast_ray_filtered(origin, direction, max_distance, SpatialQueryFilter::DEFAULT)
    }

    #[inline]
    fn visit_broadphase_ray<F: FnMut(BodyHandle, &RigidBodyState, &mut f32)>(
        &self,
        origin: Vec3,
        dir: Vec3,
        max_distance: f32,
        mut visitor: F,
    ) {
        let mut limit = max_distance;
        if self.non_moving_dirty {
            for (h, b) in self.bodies.iter() {
                if b.inv_mass == 0.0 {
                    visitor(h, b, &mut limit);
                }
            }
        } else {
            self.non_moving_broadphase
                .visit_ray_tightening(origin, dir, limit, |h, cur_limit| {
                    if let Some(b) = self.bodies.get(h) {
                        visitor(h, b, cur_limit);
                        limit = limit.min(*cur_limit);
                    }
                });
        }
        if self.moving_dirty {
            for (h, b) in self.bodies.iter() {
                if b.inv_mass > 0.0 {
                    visitor(h, b, &mut limit);
                }
            }
        } else {
            self.moving_broadphase
                .visit_ray_tightening(origin, dir, limit, |h, cur_limit| {
                    if let Some(b) = self.bodies.get(h) {
                        visitor(h, b, cur_limit);
                        limit = limit.min(*cur_limit);
                    }
                });
        }
    }

    #[inline]
    pub(crate) fn visit_broadphase_swept<F: FnMut(BodyHandle, &RigidBodyState)>(
        &self,
        origin: Vec3,
        dir: Vec3,
        query_extents: Vec3,
        max_distance: f32,
        mut visitor: F,
    ) {
        if self.non_moving_dirty {
            for (h, b) in self.bodies.iter() {
                if b.inv_mass == 0.0 {
                    visitor(h, b);
                }
            }
        } else {
            self.non_moving_broadphase.visit_swept_aabb(
                origin,
                dir,
                query_extents,
                max_distance,
                |h| {
                    if let Some(b) = self.bodies.get(h) {
                        visitor(h, b);
                    }
                },
            );
        }
        if self.moving_dirty {
            for (h, b) in self.bodies.iter() {
                if b.inv_mass > 0.0 {
                    visitor(h, b);
                }
            }
        } else {
            self.moving_broadphase.visit_swept_aabb(
                origin,
                dir,
                query_extents,
                max_distance,
                |h| {
                    if let Some(b) = self.bodies.get(h) {
                        visitor(h, b);
                    }
                },
            );
        }
    }

    /// Filtered zero-allocation BVH-accelerated oriented raycast (`PHY-006`, `GEN-008`).
    #[must_use]
    pub fn cast_ray_filtered(
        &self,
        origin: Vec3,
        direction: Vec3,
        max_distance: f32,
        filter: SpatialQueryFilter,
    ) -> Option<RayHit> {
        let dir = direction.normalize_or_zero();
        if dir == Vec3::ZERO || max_distance <= 0.0 {
            return None;
        }
        let mut closest: Option<RayHit> = None;
        let mut best_dist = max_distance;

        self.visit_broadphase_ray(origin, dir, max_distance, |handle, body, cur_limit| {
            if !filter.matches_body(handle, body.layers, body.is_sensor) {
                return;
            }
            if let Some((dist, normal)) = self.cast_ray_shape_full(
                origin,
                dir,
                best_dist,
                body.shape,
                body.position,
                body.orientation,
            ) {
                if dist < best_dist
                    || ((dist - best_dist).abs() <= 1e-6
                        && closest.is_none_or(|c| {
                            (handle.index, handle.generation) < (c.body.index, c.body.generation)
                        }))
                {
                    best_dist = dist;
                    *cur_limit = (best_dist + 1e-6).min(*cur_limit);
                    closest = Some(RayHit {
                        body: handle,
                        distance: dist,
                        point: origin + dir * dist,
                        normal,
                    });
                }
            }
        });
        closest
    }

    #[must_use]
    pub fn sweep_sphere(
        &self,
        origin: Vec3,
        radius: f32,
        direction: Vec3,
        max_distance: f32,
    ) -> Option<RayHit> {
        self.cast_shape_filtered(
            origin,
            ColliderShape::Sphere {
                radius: radius.max(0.0),
            },
            direction,
            max_distance,
            SpatialQueryFilter::DEFAULT,
        )
    }

    #[inline]
    fn sphere_ray_exit(offset_from_center: Vec3, dir: Vec3, radius: f32) -> f32 {
        let b = offset_from_center.dot(dir);
        let disc = (b * b + radius * radius - offset_from_center.length_sq()).max(0.0);
        (-b + disc.sqrt()).max(0.0)
    }

    /// Sweeps an unrotated `shape` from `origin` along unit `dir` against a `TriMesh` or
    /// `HeightField` using directional support extent plus multi-point/hemisphere probes.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn sweep_shape_against_surface(
        &self,
        origin: Vec3,
        shape: ColliderShape,
        dir: Vec3,
        max_dist: f32,
        target_shape: ColliderShape,
        target_pos: Vec3,
        target_rot: Quat,
    ) -> Option<(f32, Vec3)> {
        let mut best: Option<(f32, Vec3)> = None;
        let mut limit = max_dist;
        let mut test_probe = |probe_origin: Vec3, t_exit: f32| {
            if let Some((t_ray, n)) = self.cast_ray_shape_full(
                probe_origin,
                dir,
                limit + t_exit,
                target_shape,
                target_pos,
                target_rot,
            ) {
                let t_hit = (t_ray - t_exit).max(0.0);
                if t_hit <= limit && best.is_none_or(|(bt, _)| t_hit < bt) {
                    limit = t_hit;
                    best = Some((t_hit, n));
                }
            }
        };

        match shape {
            ColliderShape::Capsule {
                half_height,
                radius,
            } => {
                // 1. Spine hemisphere centers (lower, middle, upper) with exact sphere radius `r`.
                for y_off in [-half_height, 0.0, half_height] {
                    test_probe(origin + Vec3::Y * y_off, radius);
                }
                // 2. Near-apex lower/upper hemisphere probes to catch low steps and overhead beams.
                let cap_off = radius * 0.70;
                if dir.y <= 0.15 {
                    let u = Vec3::NEG_Y * cap_off;
                    test_probe(
                        origin + Vec3::NEG_Y * half_height + u,
                        Self::sphere_ray_exit(u, dir, radius),
                    );
                }
                if dir.y >= -0.15 {
                    let u = Vec3::Y * cap_off;
                    test_probe(
                        origin + Vec3::Y * half_height + u,
                        Self::sphere_ray_exit(u, dir, radius),
                    );
                }
                // 3. Lateral flank probes perpendicular to `dir` to catch doorway jambs and ledges.
                let horiz_len = dir.x.hypot(dir.z);
                let side = if horiz_len > 1e-4 {
                    Vec3::new(-dir.z / horiz_len, 0.0, dir.x / horiz_len)
                } else {
                    Vec3::X
                };
                let flank_r = radius * 0.80;
                let flank_exit = (1.0_f32 - 0.80 * 0.80).sqrt() * radius;
                for y_off in [-half_height, half_height] {
                    let base = origin + Vec3::Y * y_off;
                    test_probe(base + side * flank_r, flank_exit);
                    test_probe(base - side * flank_r, flank_exit);
                }
                if dir.y.abs() > 0.9 {
                    let lead_y = if dir.y < 0.0 {
                        -half_height
                    } else {
                        half_height
                    };
                    let base = origin + Vec3::Y * lead_y;
                    test_probe(base + Vec3::Z * flank_r, flank_exit);
                    test_probe(base - Vec3::Z * flank_r, flank_exit);
                }
            }
            ColliderShape::Sphere { radius } => {
                test_probe(origin, radius);
                let (t1, t2) = manifold_tangent_basis(dir);
                let flank_r = radius * 0.75;
                let flank_exit = (1.0_f32 - 0.75 * 0.75).sqrt() * radius;
                for off in [t1 * flank_r, -t1 * flank_r, t2 * flank_r, -t2 * flank_r] {
                    test_probe(origin + off, flank_exit);
                }
            }
            ColliderShape::Box { half_extents: h } => {
                let center_exit = self.shape_support_extent(shape, dir);
                test_probe(origin, center_exit);
                for sx in [-1.0_f32, 1.0_f32] {
                    for sy in [-1.0_f32, 1.0_f32] {
                        for sz in [-1.0_f32, 1.0_f32] {
                            let corner = Vec3::new(sx * h.x, sy * h.y, sz * h.z);
                            let proj = corner.dot(dir);
                            if proj > 1e-4 {
                                test_probe(origin + corner * 0.96, 0.04 * proj);
                            }
                        }
                    }
                }
            }
            ColliderShape::Cylinder {
                half_height,
                radius,
            } => {
                let center_exit = self.shape_support_extent(shape, dir);
                test_probe(origin, center_exit);
                let horiz_len = dir.x.hypot(dir.z);
                let side = if horiz_len > 1e-4 {
                    Vec3::new(-dir.z / horiz_len, 0.0, dir.x / horiz_len)
                } else {
                    Vec3::X
                };
                let flank_r = radius * 0.80;
                let flank_exit = (1.0_f32 - 0.80 * 0.80).sqrt() * radius;
                for y_off in [-half_height * 0.94, half_height * 0.94] {
                    let base = origin + Vec3::Y * y_off;
                    test_probe(base, radius);
                    test_probe(base + side * flank_r, flank_exit);
                    test_probe(base - side * flank_r, flank_exit);
                }
            }
            _ => {
                let support_r = self.shape_support_extent(shape, dir);
                test_probe(origin, support_r);
            }
        }
        best
    }

    /// Transforms world-space query half-extents into a target body's local frame (`|R^T| * query_ext`),
    /// preserving rotational invariance for spheres and vertical-axis projection for capsules.
    #[inline]
    fn local_query_extents(shape: ColliderShape, query_ext: Vec3, target_rot: Quat) -> Vec3 {
        match shape {
            ColliderShape::Sphere { radius } => Vec3::splat(radius),
            ColliderShape::Capsule {
                half_height,
                radius,
            } => {
                let ax = target_rot * Vec3::X;
                let ay = target_rot * Vec3::Y;
                let az = target_rot * Vec3::Z;
                Vec3::new(
                    ax.y.abs() * half_height + radius,
                    ay.y.abs() * half_height + radius,
                    az.y.abs() * half_height + radius,
                )
            }
            _ => {
                let ax = (target_rot * Vec3::X).abs();
                let ay = (target_rot * Vec3::Y).abs();
                let az = (target_rot * Vec3::Z).abs();
                Vec3::new(ax.dot(query_ext), ay.dot(query_ext), az.dot(query_ext))
            }
        }
    }

    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn cast_shape_against_target(
        &self,
        origin: Vec3,
        shape: ColliderShape,
        query_ext: Vec3,
        dir: Vec3,
        max_dist: f32,
        target_shape: ColliderShape,
        target_pos: Vec3,
        target_rot: Quat,
    ) -> Option<(f32, Vec3)> {
        if let ColliderShape::Compound { compound_id } = target_shape {
            let comp = self.compounds.get(compound_id as usize)?;
            let mut best: Option<(f32, Vec3)> = None;
            let mut limit = max_dist;
            for child in &comp.children {
                let cp = target_pos + target_rot * child.local_position;
                let cr = (target_rot * child.local_rotation).normalize();
                if let Some((t, n)) = self.cast_shape_against_target(
                    origin,
                    shape,
                    query_ext,
                    dir,
                    limit,
                    child.shape,
                    cp,
                    cr,
                ) {
                    if t <= limit && best.is_none_or(|(bt, _)| t < bt) {
                        limit = t;
                        best = Some((t, n));
                    }
                }
            }
            return best;
        }

        if let (ColliderShape::Sphere { radius: r }, ColliderShape::Sphere { radius: br }) =
            (shape, target_shape)
        {
            let sum_r = br + r;
            let oc = origin - target_pos;
            let b = oc.dot(dir);
            let c = oc.dot(oc) - sum_r * sum_r;
            if c < 0.0 {
                let out_n = if oc.length_sq() > 1e-10 {
                    oc.normalize_or_zero()
                } else {
                    -dir
                };
                return (out_n.dot(dir) < -1e-5).then_some((0.0, out_n));
            }
            let disc = b * b - c;
            if disc >= 0.0 {
                let t = -b - disc.sqrt();
                return (0.0..=max_dist).contains(&t).then(|| {
                    let center_at_hit = origin + dir * t;
                    (t, (center_at_hit - target_pos).normalize_or_zero())
                });
            }
            return None;
        }

        let target_aabb = self.shape_world_aabb(target_shape, target_pos, target_rot);
        let expanded = Aabb {
            min: target_aabb.min - query_ext,
            max: target_aabb.max + query_ext,
        };
        let aabb_hit = expanded.cast_ray(origin, dir, max_dist);
        if !expanded.contains_point(origin) && aabb_hit.is_none() {
            return None;
        }

        let local_ext = Self::local_query_extents(shape, query_ext, target_rot);
        match target_shape {
            ColliderShape::Box { half_extents } => cast_ray_oriented_shape(
                origin,
                dir,
                max_dist,
                ColliderShape::Box {
                    half_extents: half_extents + local_ext,
                },
                target_pos,
                target_rot,
                &self.convex_hulls,
                &self.trimeshes,
                &self.heightfields,
            ),
            ColliderShape::Cylinder {
                half_height,
                radius,
            } => cast_ray_oriented_shape(
                origin,
                dir,
                max_dist,
                ColliderShape::Cylinder {
                    half_height: half_height + local_ext.y,
                    radius: radius + local_ext.x.max(local_ext.z),
                },
                target_pos,
                target_rot,
                &self.convex_hulls,
                &self.trimeshes,
                &self.heightfields,
            ),
            ColliderShape::Capsule {
                half_height,
                radius,
            } => {
                let r_add = local_ext.x.max(local_ext.z);
                cast_ray_oriented_shape(
                    origin,
                    dir,
                    max_dist,
                    ColliderShape::Capsule {
                        half_height: half_height + (local_ext.y - r_add).max(0.0),
                        radius: radius + r_add,
                    },
                    target_pos,
                    target_rot,
                    &self.convex_hulls,
                    &self.trimeshes,
                    &self.heightfields,
                )
            }
            ColliderShape::ConvexHull { hull_id } => {
                let hull = self.convex_hulls.get(hull_id as usize)?;
                if hull.points.is_empty() {
                    return None;
                }
                let initial_pt = target_pos + target_rot * hull.points[0];
                cast_ray_gjk_support(
                    origin,
                    dir,
                    max_dist,
                    |d| {
                        hull.support_world(target_pos, target_rot, d)
                            - shape_support_world(
                                shape,
                                Vec3::ZERO,
                                Quat::IDENTITY,
                                -d,
                                &self.convex_hulls,
                            )
                    },
                    initial_pt,
                )
            }
            ColliderShape::TriMesh { .. } | ColliderShape::HeightField { .. } => self
                .sweep_shape_against_surface(
                    origin,
                    shape,
                    dir,
                    max_dist,
                    target_shape,
                    target_pos,
                    target_rot,
                ),
            _ => aabb_hit,
        }
    }

    /// Filtered BVH-accelerated convex shape-cast (`Box`, `Sphere`, `Capsule`, `ConvexHull`, `Compound`) via Minkowski sum (`PHY-006`).
    #[must_use]
    pub fn cast_shape_filtered(
        &self,
        origin: Vec3,
        shape: ColliderShape,
        direction: Vec3,
        max_distance: f32,
        filter: SpatialQueryFilter,
    ) -> Option<RayHit> {
        let dir = direction.normalize_or_zero();
        if dir == Vec3::ZERO || max_distance.is_nan() || max_distance <= 0.0 {
            return None;
        }
        let query_ext = self.shape_half_extents(shape);
        let mut closest: Option<RayHit> = None;
        let mut best_dist = max_distance;

        self.visit_broadphase_swept(origin, dir, query_ext, max_distance, |handle, body| {
            if !filter.matches_body(handle, body.layers, body.is_sensor) {
                return;
            }
            if let Some((dist, normal)) = self.cast_shape_against_target(
                origin,
                shape,
                query_ext,
                dir,
                best_dist,
                body.shape,
                body.position,
                body.orientation,
            ) {
                if dist <= max_distance
                    && (dist < best_dist - 1e-6
                        || ((dist - best_dist).abs() <= 1e-6
                            && closest.is_none_or(|c| {
                                (handle.index, handle.generation)
                                    < (c.body.index, c.body.generation)
                            })))
                {
                    best_dist = dist;
                    let contact_offset = self.shape_support_extent(shape, -normal);
                    closest = Some(RayHit {
                        body: handle,
                        distance: dist,
                        point: origin + dir * dist - normal * contact_offset,
                        normal,
                    });
                }
            }
        });
        closest
    }

    /// Zero-allocation visitor over all collider handles containing `point` matching `filter` (`PHY-006`).
    pub fn visit_point_intersections(
        &self,
        point: Vec3,
        filter: SpatialQueryFilter,
        mut visitor: impl FnMut(BodyHandle),
    ) {
        let mut test_body = |handle: BodyHandle, body: &RigidBodyState| {
            if !filter.matches_body(handle, body.layers, body.is_sensor) {
                return;
            }
            let inside = match body.shape {
                ColliderShape::Sphere { radius } => {
                    (point - body.position).length_sq() <= radius * radius
                }
                ColliderShape::Box { half_extents } => {
                    let lp = body.orientation.conjugate() * (point - body.position);
                    lp.x.abs() <= half_extents.x
                        && lp.y.abs() <= half_extents.y
                        && lp.z.abs() <= half_extents.z
                }
                ColliderShape::Capsule {
                    half_height,
                    radius,
                } => {
                    let lp = body.orientation.conjugate() * (point - body.position);
                    let clamped_y = safe_clamp(lp.y, -half_height, half_height);
                    (lp - Vec3::new(0.0, clamped_y, 0.0)).length_sq() <= radius * radius
                }
                ColliderShape::Cylinder {
                    half_height,
                    radius,
                } => {
                    let lp = body.orientation.conjugate() * (point - body.position);
                    lp.y.abs() <= half_height && (lp.x * lp.x + lp.z * lp.z) <= radius * radius
                }
                _ => self.body_world_aabb(body).contains_point(point),
            };
            if inside {
                visitor(handle);
            }
        };

        if self.non_moving_dirty {
            for (h, b) in self.bodies.iter() {
                if b.inv_mass == 0.0 {
                    test_body(h, b);
                }
            }
        } else {
            self.non_moving_broadphase.visit_point(point, |h| {
                if let Some(b) = self.bodies.get(h) {
                    test_body(h, b);
                }
            });
        }
        if self.moving_dirty {
            for (h, b) in self.bodies.iter() {
                if b.inv_mass > 0.0 {
                    test_body(h, b);
                }
            }
        } else {
            self.moving_broadphase.visit_point(point, |h| {
                if let Some(b) = self.bodies.get(h) {
                    test_body(h, b);
                }
            });
        }
    }

    /// Returns all collider handles containing `point` matching `filter` via BVH point traversal (`PHY-006`).
    #[must_use]
    pub fn point_intersections(&self, point: Vec3, filter: SpatialQueryFilter) -> Vec<BodyHandle> {
        let mut hits = Vec::new();
        self.visit_point_intersections(point, filter, |h| hits.push(h));
        hits.sort_by_key(|h| (h.index, h.generation));
        hits.dedup();
        hits
    }

    /// Zero-allocation visitor over all collider handles overlapping `query_aabb` matching `filter` (`PHY-006`).
    pub fn visit_aabb_intersections(
        &self,
        query_aabb: Aabb,
        filter: SpatialQueryFilter,
        mut visitor: impl FnMut(BodyHandle),
    ) {
        let mut test_body = |h: BodyHandle, b: &RigidBodyState| {
            if filter.matches_body(h, b.layers, b.is_sensor)
                && self.body_world_aabb(b).intersects(&query_aabb)
            {
                visitor(h);
            }
        };
        if self.non_moving_dirty {
            for (h, b) in self.bodies.iter() {
                if b.inv_mass == 0.0 {
                    test_body(h, b);
                }
            }
        } else {
            self.non_moving_broadphase.visit_aabb(query_aabb, |h| {
                if let Some(b) = self.bodies.get(h) {
                    test_body(h, b);
                }
            });
        }
        if self.moving_dirty {
            for (h, b) in self.bodies.iter() {
                if b.inv_mass > 0.0 {
                    test_body(h, b);
                }
            }
        } else {
            self.moving_broadphase.visit_aabb(query_aabb, |h| {
                if let Some(b) = self.bodies.get(h) {
                    test_body(h, b);
                }
            });
        }
    }

    /// Resolves any residual overlap between a vertical character capsule and nearby solid colliders,
    /// returning `(resolved_pos, maybe_pushed_dynamic_body)` with zero force when separated (`PHY-001`, `PHY-004`).
    pub fn depenetrate_character_capsule(
        &mut self,
        pos: Vec3,
        half_height: f32,
        radius: f32,
        max_push_impulse: f32,
        filter: SpatialQueryFilter,
    ) -> (Vec3, Option<BodyHandle>) {
        self.depenetrate_character_capsule_with_slope(
            pos,
            half_height,
            radius,
            0.707_106_77,
            max_push_impulse,
            filter,
        )
    }

    /// Resolves any residual overlap between a vertical character capsule and nearby solid colliders,
    /// lifting purely vertically (`+Y`) out of walkable immovable slopes (`floor_n.y >= max_slope_cos`)
    /// so uneven ground never causes involuntary downhill horizontal sliding (`PHY-001`, `PHY-004`).
    pub fn depenetrate_character_capsule_with_slope(
        &mut self,
        mut pos: Vec3,
        half_height: f32,
        radius: f32,
        max_slope_cos: f32,
        max_push_impulse: f32,
        filter: SpatialQueryFilter,
    ) -> (Vec3, Option<BodyHandle>) {
        let cap = ColliderShape::Capsule {
            half_height,
            radius,
        };
        let query_ext = Vec3::new(radius + 0.15, half_height + radius + 0.15, radius + 0.15);
        let mut candidates = std::mem::take(&mut self.depen_candidates_scratch);
        candidates.clear();
        self.visit_aabb_intersections(Aabb::from_center_extents(pos, query_ext), filter, |h| {
            candidates.push(h);
        });
        let slope_cos = max_slope_cos.clamp(0.1, 1.0);
        let mut pushed = None;
        for _iter in 0..3 {
            let mut any_hit = false;
            for &h in &candidates {
                let Some(b) = self.bodies.get(h).copied() else {
                    continue;
                };
                if b.is_sensor {
                    continue;
                }
                let hits = self.collide_shapes_full_multi(
                    cap,
                    pos,
                    Quat::IDENTITY,
                    b.shape,
                    b.position,
                    b.orientation,
                );
                for &m in hits.as_slice() {
                    let max_p = m.penetrations[..m.point_count]
                        .iter()
                        .copied()
                        .fold(0.0_f32, f32::max);
                    if max_p <= 0.001 {
                        continue;
                    }
                    any_hit = true;
                    let immovable = b.inv_mass <= 1e-5
                        || (b.locked_axes.0 & 0b111_111) == 0b111_111
                        || (b.locked_axes.0 & 0b000_111) == 0b000_111;
                    if immovable {
                        let floor_ny = -m.normal.y;
                        if floor_ny >= slope_cos {
                            pos.y += max_p / floor_ny;
                        } else {
                            pos -= m.normal * max_p;
                        }
                    } else {
                        let crate_share = 0.45;
                        if let Some(bm) = self.bodies.get_mut(h) {
                            let shift = bm
                                .locked_axes
                                .filter_linear(m.normal * (max_p * crate_share));
                            bm.position += shift;
                            bm.sleeping = false;
                            bm.sleep_frames = 0;
                        }
                        self.moving_dirty = true;
                        pos -= m.normal * (max_p * (1.0 - crate_share));
                        if max_push_impulse > 0.0 && m.normal.y > -0.65 {
                            let horiz_n =
                                Vec3::new(m.normal.x, 0.0, m.normal.z).normalize_or_zero();
                            if horiz_n != Vec3::ZERO {
                                self.apply_impulse_at_point(
                                    h,
                                    horiz_n * (max_push_impulse * 0.35),
                                    m.points[0],
                                );
                                pushed = Some(h);
                            }
                        }
                    }
                }
            }
            if !any_hit {
                break;
            }
        }
        self.depen_candidates_scratch = candidates;
        (pos, pushed)
    }

    /// Returns all collider handles overlapping `query_aabb` matching `filter` (`PHY-006`).
    #[must_use]
    pub fn aabb_intersections(
        &self,
        query_aabb: Aabb,
        filter: SpatialQueryFilter,
    ) -> Vec<BodyHandle> {
        let mut hits = Vec::new();
        self.visit_aabb_intersections(query_aabb, filter, |h| hits.push(h));
        hits.sort_by_key(|h| (h.index, h.generation));
        hits.dedup();
        hits
    }

    /// Casts a ray against an indexed static triangle mesh (`PHY-001`).
    #[must_use]
    pub fn cast_ray_trimesh(
        origin: Vec3,
        direction: Vec3,
        max_distance: f32,
        vertices: &[Vec3],
        indices: &[u32],
    ) -> Option<(f32, Vec3)> {
        let dir = direction.normalize_or_zero();
        if dir == Vec3::ZERO || max_distance <= 0.0 {
            return None;
        }
        let mut best: Option<(f32, Vec3)> = None;
        let mut limit = max_distance;
        for tri in indices.chunks_exact(3) {
            let (Some(&v0), Some(&v1), Some(&v2)) = (
                vertices.get(tri[0] as usize),
                vertices.get(tri[1] as usize),
                vertices.get(tri[2] as usize),
            ) else {
                continue;
            };
            if let Some((t, n)) = ray_intersect_triangle(origin, dir, v0, v1, v2, limit) {
                limit = t;
                best = Some((t, n));
            }
        }
        best
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::RigidBodyDesc;

    fn box_desc(pos: Vec3, inv_mass: f32) -> RigidBodyDesc {
        RigidBodyDesc {
            position: pos,
            velocity: Vec3::ZERO,
            half_extents: Vec3::splat(0.5),
            inv_mass,
            restitution: 0.0,
            friction: 0.5,
        }
    }

    #[test]
    fn broadphase_ray_tightening_prunes_far_static_and_dynamic_bodies() {
        let mut world = PhysicsWorld::new();
        let mut static_handles = Vec::new();
        let mut dynamic_handles = Vec::new();
        for i in 0..32u32 {
            let x = 2.0 + (i as f32) * 4.0;
            let sh = world.add_body(box_desc(Vec3::new(x, 0.0, 0.0), 0.0));
            static_handles.push(sh);
            let dh = world.add_body(box_desc(Vec3::new(x + 2.0, 0.0, 0.0), 1.0));
            dynamic_handles.push(dh);
        }
        world.rebuild_broadphase();

        let origin = Vec3::new(-2.0, 0.0, 0.0);
        let dir = Vec3::X;
        let mut visited = 0usize;
        let mut closest: Option<(BodyHandle, f32)> = None;
        world.visit_broadphase_ray(origin, dir, 200.0, |h, b, cur_limit| {
            visited += 1;
            if let Some((t, _)) = world.cast_ray_shape_full(
                origin,
                dir,
                *cur_limit,
                b.shape,
                b.position,
                b.orientation,
            ) {
                if closest.is_none_or(|(_, bt)| t < bt) {
                    closest = Some((h, t));
                    *cur_limit = (t + 1e-6).min(*cur_limit);
                }
            }
        });
        assert_eq!(closest.map(|(h, _)| h), Some(static_handles[0]));
        assert!(
            visited < 8,
            "expected live tightening to prune far static + dynamic bodies, visited {visited}"
        );

        // Verify `cast_ray_filtered` returns the exact nearest hit (static or dynamic).
        let hit = world
            .cast_ray_filtered(origin, dir, 200.0, SpatialQueryFilter::DEFAULT)
            .expect("hit nearest static body");
        assert_eq!(hit.body, static_handles[0]);
        assert!((hit.distance - 3.5).abs() < 1e-4);

        // Excluding the nearest static body should cleanly hit the nearest dynamic body at x = 4.0.
        let hit_dyn = world
            .cast_ray_filtered(
                origin,
                dir,
                200.0,
                SpatialQueryFilter {
                    excluded: Some(static_handles[0]),
                    ..SpatialQueryFilter::DEFAULT
                },
            )
            .expect("hit nearest dynamic body");
        assert_eq!(hit_dyn.body, dynamic_handles[0]);
        assert!((hit_dyn.distance - 5.5).abs() < 1e-4);
    }

    #[test]
    fn broadphase_ray_tightening_preserves_canonical_tie_break() {
        let mut world = PhysicsWorld::new();
        let h0 = world.add_body(box_desc(Vec3::new(5.0, 0.0, 0.0), 0.0));
        let h1 = world.add_body(box_desc(Vec3::new(5.0, 0.0, 0.0), 1.0));
        assert!(h0.index < h1.index);
        world.rebuild_broadphase();

        let hit = world
            .cast_ray_filtered(
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::X,
                20.0,
                SpatialQueryFilter::DEFAULT,
            )
            .expect("tie hit");
        assert_eq!(hit.body, h0);
    }
}
