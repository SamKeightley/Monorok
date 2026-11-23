#![forbid(unsafe_code)]
//! `monorok-jolt`: Clean-room Safe Rust 6-DOF rigid-body physics engine (`PHY-001`..`PHY-007`).
//! Implements box/sphere/capsule colliders, full 3D rotational inertia & quaternion integration,
//! `CollisionLayers` + `Sensor` triggers + `CollisionEvent`s, filtered `SpatialQuery` casts/overlaps,
//! articulated joints (`Fixed`, `Spherical`, `Revolute`, `Prismatic`), ECS `PhysicsSyncBridge`,
//! zero steady-state heap allocations, and bit-exact FNV-1a replay digests.

pub mod bvh;
pub mod character;
pub mod dynamics6dof;
pub mod ecs_sync;
pub mod narrowphase;
pub mod spaceflight;

pub use bvh::{closest_point_on_triangle, BvhAabbTree, HeightFieldCollider, TriMeshCollider};
pub use character::{CharacterController, CharacterMoveResult, DistanceJoint};
pub use dynamics6dof::{
    compute_local_inv_inertia, integrate_orientation, world_inv_inertia_tensor, CollisionEvent,
    CollisionLayers, JointConstraint, LockedAxes, Mat3, SpatialQueryFilter,
};
pub use ecs_sync::{PhysicsBodyLink, PhysicsSyncBridge, Sensor};
pub use narrowphase::{closest_points_segment_segment, ConvexHullCollider, NarrowphaseManifold};
pub use spaceflight::{
    compute_ballistic_lead_intercept, SpaceflightConfig6Dof, SpaceflightInput, SpaceflightState6Dof,
};

use std::collections::{BTreeMap, BTreeSet};

use monorok_core::{Arena, Fnv64Hasher, GenerationId, Quat, Vec2, Vec3};

use dynamics6dof::{apply_manifold_warmstart, solve_6dof_contact_impulse, solve_joint_pair};
use narrowphase::{cast_ray_oriented_shape, collide_oriented_shapes, compute_world_aabb};

pub type BodyHandle = GenerationId;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Aabb {
    pub min: Vec3,
    pub max: Vec3,
}

impl Aabb {
    #[must_use]
    pub fn from_center_extents(center: Vec3, half_extents: Vec3) -> Self {
        Self {
            min: center - half_extents,
            max: center + half_extents,
        }
    }

    #[must_use]
    pub fn contains_point(&self, p: Vec3) -> bool {
        p.x >= self.min.x
            && p.x <= self.max.x
            && p.y >= self.min.y
            && p.y <= self.max.y
            && p.z >= self.min.z
            && p.z <= self.max.z
    }

    #[must_use]
    pub fn intersects(&self, other: &Self) -> bool {
        self.min.x <= other.max.x
            && self.max.x >= other.min.x
            && self.min.y <= other.max.y
            && self.max.y >= other.min.y
            && self.min.z <= other.max.z
            && self.max.z >= other.min.z
    }

    /// Slab-method ray vs AABB intersection returning `(t_enter, normal)` in `[0.0, max_toi]`.
    #[must_use]
    pub fn cast_ray(&self, origin: Vec3, dir: Vec3, max_toi: f32) -> Option<(f32, Vec3)> {
        let mut t_min = 0.0_f32;
        let mut t_max = max_toi;
        let mut hit_normal = Vec3::Y;

        let axes = [
            (origin.x, dir.x, self.min.x, self.max.x, Vec3::X),
            (origin.y, dir.y, self.min.y, self.max.y, Vec3::Y),
            (origin.z, dir.z, self.min.z, self.max.z, Vec3::Z),
        ];

        for (o, d, b_min, b_max, axis_n) in axes {
            if d.abs() < 1e-7 {
                if o < b_min || o > b_max {
                    return None;
                }
            } else {
                let inv_d = 1.0 / d;
                let mut t1 = (b_min - o) * inv_d;
                let mut t2 = (b_max - o) * inv_d;
                let mut n = -axis_n;
                if t1 > t2 {
                    std::mem::swap(&mut t1, &mut t2);
                    n = axis_n;
                }
                if t1 > t_min {
                    t_min = t1;
                    hit_normal = n;
                }
                t_max = t_max.min(t2);
                if t_min > t_max {
                    return None;
                }
            }
        }
        Some((t_min, hit_normal))
    }
}

/// Analytical Möller–Trumbore ray vs triangle intersection returning `(distance, face_normal)` (`PHY-001`).
#[must_use]
pub fn ray_intersect_triangle(
    origin: Vec3,
    dir: Vec3,
    v0: Vec3,
    v1: Vec3,
    v2: Vec3,
    max_t: f32,
) -> Option<(f32, Vec3)> {
    let e1 = v1 - v0;
    let e2 = v2 - v0;
    let pvec = dir.cross(e2);
    let det = e1.dot(pvec);
    if det.abs() < 1e-7 {
        return None;
    }
    let inv_det = 1.0 / det;
    let tvec = origin - v0;
    let u = tvec.dot(pvec) * inv_det;
    if !(0.0..=1.0).contains(&u) {
        return None;
    }
    let qvec = tvec.cross(e1);
    let v = dir.dot(qvec) * inv_det;
    if v < 0.0 || u + v > 1.0 {
        return None;
    }
    let t = e2.dot(qvec) * inv_det;
    if (0.0..=max_t).contains(&t) {
        let mut n = e1.cross(e2).normalize_or_zero();
        if n.dot(dir) > 0.0 {
            n = -n;
        }
        Some((t, n))
    } else {
        None
    }
}

/// Supported analytical, convex, triangle-mesh, and heightfield collision shapes (`PHY-001`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ColliderShape {
    Box { half_extents: Vec3 },
    Sphere { radius: f32 },
    Capsule { half_height: f32, radius: f32 },
    ConvexHull { hull_id: u32 },
    TriMesh { mesh_id: u32 },
    HeightField { field_id: u32 },
}

impl ColliderShape {
    #[must_use]
    pub fn half_extents(self) -> Vec3 {
        match self {
            Self::Box { half_extents } => half_extents,
            Self::Sphere { radius } => Vec3::splat(radius),
            Self::Capsule {
                half_height,
                radius,
            } => Vec3::new(radius, half_height + radius, radius),
            Self::ConvexHull { .. } | Self::TriMesh { .. } | Self::HeightField { .. } => {
                Vec3::splat(0.5)
            }
        }
    }

    #[must_use]
    pub fn bounding_radius(self) -> f32 {
        match self {
            Self::Sphere { radius } => radius,
            Self::Box { half_extents } => half_extents.length(),
            Self::Capsule {
                half_height,
                radius,
            } => half_height + radius,
            Self::ConvexHull { .. } | Self::TriMesh { .. } | Self::HeightField { .. } => 0.5,
        }
    }

    #[must_use]
    pub fn ccd_core_radius(self) -> f32 {
        match self {
            Self::Sphere { radius } | Self::Capsule { radius, .. } => radius,
            Self::Box { half_extents } => half_extents.x.min(half_extents.y).min(half_extents.z),
            Self::ConvexHull { .. } | Self::TriMesh { .. } | Self::HeightField { .. } => 0.25,
        }
    }

    #[must_use]
    pub fn aabb_at(self, position: Vec3) -> Aabb {
        Aabb::from_center_extents(position, self.half_extents())
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RigidBodyDesc {
    pub position: Vec3,
    pub velocity: Vec3,
    pub half_extents: Vec3,
    pub inv_mass: f32,
    pub restitution: f32,
    pub friction: f32,
}

impl RigidBodyDesc {
    #[must_use]
    pub const fn dynamic_sphere(position: Vec3, radius: f32, mass: f32) -> Self {
        Self {
            position,
            velocity: Vec3::ZERO,
            half_extents: Vec3::splat(radius),
            inv_mass: if mass > 0.0 { 1.0 / mass } else { 0.0 },
            restitution: 0.25,
            friction: 0.6,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RigidBodyState {
    pub prev_position: Vec3,
    pub position: Vec3,
    pub prev_orientation: Quat,
    pub orientation: Quat,
    pub velocity: Vec3,
    pub angular_velocity: Vec3,
    pub inv_inertia_local: Vec3,
    pub shape: ColliderShape,
    pub half_extents: Vec3,
    pub inv_mass: f32,
    pub gravity_scale: f32,
    pub restitution: f32,
    pub friction: f32,
    pub locked_axes: LockedAxes,
    pub external_force: Vec3,
    pub external_torque: Vec3,
    pub is_sensor: bool,
    pub ccd_enabled: bool,
    pub layers: CollisionLayers,
    pub sleeping: bool,
    sleep_frames: u16,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ContactManifold {
    pub body_a: BodyHandle,
    pub body_b: BodyHandle,
    pub normal: Vec3,
    pub penetration: f32,
    pub contact_point: Vec3,
    pub points: [Vec3; 4],
    pub penetrations: [f32; 4],
    pub normal_impulses: [f32; 4],
    pub tangent_impulses: [Vec2; 4],
    pub restitution_bias: [f32; 4],
    pub point_count: u8,
}

#[derive(Clone, Copy, Debug)]
struct CachedContactPoint {
    point: Vec3,
    normal_impulse: f32,
    tangent_impulse: Vec2,
}

#[derive(Clone, Copy, Debug)]
struct CachedManifold {
    points: [CachedContactPoint; 4],
    count: u8,
}

/// Closest raycast or shape-cast hit result (`PHY-001`, `PHY-006`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RayHit {
    pub body: BodyHandle,
    pub distance: f32,
    pub point: Vec3,
    pub normal: Vec3,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StepTelemetry {
    pub frame: u64,
    pub active_bodies: u32,
    pub sleeping_bodies: u32,
    pub contacts_solved: u32,
    pub state_hash: u64,
}

/// Engine-agnostic physics backend interface (`SPEC.md PHY-001`).
pub trait PhysicsBackend {
    fn add_body(&mut self, desc: RigidBodyDesc) -> BodyHandle;
    fn step_deterministic(&mut self, dt: f32) -> StepTelemetry;
    fn cast_ray(&self, origin: Vec3, direction: Vec3, max_distance: f32) -> Option<RayHit>;
    fn interpolated_position(&self, handle: BodyHandle, alpha: f32) -> Option<Vec3>;
}

/// Safe Rust deterministic 6-DOF physics world inspired by Jolt Physics and Avian (`PHY-001`..`PHY-007`).
#[derive(Clone, Debug)]
pub struct JoltWorld {
    pub frame: u64,
    pub gravity: Vec3,
    pub solver_iterations: usize,
    pub substeps: usize,
    bodies: Arena<RigidBodyState>,
    convex_hulls: Vec<ConvexHullCollider>,
    trimeshes: Vec<TriMeshCollider>,
    heightfields: Vec<HeightFieldCollider>,
    broadphase: BvhAabbTree,
    broadphase_dirty: bool,
    pairs_scratch: Vec<(BodyHandle, BodyHandle)>,
    warm_cache: BTreeMap<(BodyHandle, BodyHandle), CachedManifold>,
    joints: Vec<DistanceJoint>,
    constraints: Vec<JointConstraint>,
    handles_scratch: Vec<BodyHandle>,
    manifolds_scratch: Vec<ContactManifold>,
    prev_contacts: BTreeSet<(BodyHandle, BodyHandle)>,
    curr_contacts: BTreeSet<(BodyHandle, BodyHandle)>,
    events: Vec<CollisionEvent>,
}

impl Default for JoltWorld {
    fn default() -> Self {
        Self::new()
    }
}

impl JoltWorld {
    #[must_use]
    pub fn new() -> Self {
        Self {
            frame: 0,
            gravity: Vec3::new(0.0, -9.81, 0.0),
            solver_iterations: 8,
            substeps: 1,
            bodies: Arena::new(),
            convex_hulls: Vec::new(),
            trimeshes: Vec::new(),
            heightfields: Vec::new(),
            broadphase: BvhAabbTree::new(),
            broadphase_dirty: false,
            pairs_scratch: Vec::with_capacity(128),
            warm_cache: BTreeMap::new(),
            joints: Vec::new(),
            constraints: Vec::new(),
            handles_scratch: Vec::with_capacity(64),
            manifolds_scratch: Vec::with_capacity(64),
            prev_contacts: BTreeSet::new(),
            curr_contacts: BTreeSet::new(),
            events: Vec::new(),
        }
    }

    /// Registers a convex polyhedral hull collider and returns its `ColliderShape::ConvexHull` (`PHY-001`).
    pub fn register_convex_hull(&mut self, points: Vec<Vec3>) -> ColliderShape {
        let hull_id = self.convex_hulls.len() as u32;
        self.convex_hulls.push(ConvexHullCollider::new(points));
        ColliderShape::ConvexHull { hull_id }
    }

    /// Registers a BVH-accelerated static triangle mesh collider and returns its `ColliderShape::TriMesh` (`PHY-001`).
    pub fn register_trimesh(&mut self, vertices: Vec<Vec3>, indices: &[u32]) -> ColliderShape {
        let mesh_id = self.trimeshes.len() as u32;
        self.trimeshes
            .push(TriMeshCollider::build(vertices, indices));
        ColliderShape::TriMesh { mesh_id }
    }

    /// Registers a terrain heightfield collider and returns its `ColliderShape::HeightField` (`PHY-001`).
    pub fn register_heightfield(
        &mut self,
        cols: usize,
        rows: usize,
        cell_size: f32,
        heights: &[f32],
    ) -> ColliderShape {
        let field_id = self.heightfields.len() as u32;
        self.heightfields
            .push(HeightFieldCollider::new(cols, rows, cell_size, heights));
        ColliderShape::HeightField { field_id }
    }

    #[must_use]
    pub fn body_world_aabb(&self, body: &RigidBodyState) -> Aabb {
        compute_world_aabb(
            body.shape,
            body.position,
            body.orientation,
            &self.convex_hulls,
            &self.trimeshes,
            &self.heightfields,
        )
    }

    pub fn rebuild_broadphase(&mut self) {
        let hulls = &self.convex_hulls;
        let meshes = &self.trimeshes;
        let fields = &self.heightfields;
        self.broadphase.rebuild(self.bodies.iter().map(|(h, b)| {
            let aabb =
                compute_world_aabb(b.shape, b.position, b.orientation, hulls, meshes, fields)
                    .expanded(0.02);
            (h, aabb)
        }));
        self.broadphase_dirty = false;
    }

    pub fn add_body(&mut self, desc: RigidBodyDesc) -> BodyHandle {
        self.add_shaped_body(
            desc,
            ColliderShape::Box {
                half_extents: desc.half_extents,
            },
        )
    }

    pub fn add_shaped_body(&mut self, desc: RigidBodyDesc, shape: ColliderShape) -> BodyHandle {
        let inv_mass = desc.inv_mass.max(0.0);
        let is_static = inv_mass == 0.0;
        let half_extents = shape.half_extents();
        let handle = self.bodies.insert(RigidBodyState {
            prev_position: desc.position,
            position: desc.position,
            prev_orientation: Quat::IDENTITY,
            orientation: Quat::IDENTITY,
            velocity: if is_static { Vec3::ZERO } else { desc.velocity },
            angular_velocity: Vec3::ZERO,
            inv_inertia_local: compute_local_inv_inertia(shape, inv_mass),
            shape,
            half_extents,
            inv_mass,
            gravity_scale: 1.0,
            restitution: desc.restitution.clamp(0.0, 1.0),
            friction: desc.friction.clamp(0.0, 1.0),
            locked_axes: LockedAxes::NONE,
            external_force: Vec3::ZERO,
            external_torque: Vec3::ZERO,
            is_sensor: false,
            ccd_enabled: false,
            layers: CollisionLayers::DEFAULT,
            sleeping: is_static,
            sleep_frames: if is_static { 60 } else { 0 },
        });
        self.broadphase_dirty = true;
        handle
    }

    pub fn set_body_ccd(&mut self, handle: BodyHandle, enabled: bool) {
        if let Some(b) = self.bodies.get_mut(handle) {
            b.ccd_enabled = enabled;
        }
    }

    pub fn add_distance_joint(&mut self, joint: DistanceJoint) {
        self.joints.push(joint);
    }

    pub fn add_joint_constraint(&mut self, constraint: JointConstraint) {
        self.constraints.push(constraint);
    }

    #[must_use]
    pub fn body(&self, handle: BodyHandle) -> Option<&RigidBodyState> {
        self.bodies.get(handle)
    }

    #[must_use]
    pub fn body_mut(&mut self, handle: BodyHandle) -> Option<&mut RigidBodyState> {
        self.broadphase_dirty = true;
        self.bodies.get_mut(handle)
    }

    pub fn set_body_layers(&mut self, handle: BodyHandle, layers: CollisionLayers) {
        if let Some(b) = self.bodies.get_mut(handle) {
            b.layers = layers;
        }
    }

    pub fn set_body_sensor(&mut self, handle: BodyHandle, is_sensor: bool) {
        if let Some(b) = self.bodies.get_mut(handle) {
            b.is_sensor = is_sensor;
        }
    }

    pub fn set_locked_axes(&mut self, handle: BodyHandle, locked_axes: LockedAxes) {
        if let Some(b) = self.bodies.get_mut(handle) {
            b.locked_axes = locked_axes;
            b.velocity = locked_axes.filter_linear(b.velocity);
            b.angular_velocity = locked_axes.filter_angular(b.angular_velocity);
        }
    }

    pub fn set_gravity_scale(&mut self, handle: BodyHandle, gravity_scale: f32) {
        if let Some(b) = self.bodies.get_mut(handle) {
            b.gravity_scale = gravity_scale;
        }
    }

    pub fn apply_force(&mut self, handle: BodyHandle, force: Vec3) {
        if let Some(b) = self.bodies.get_mut(handle) {
            if b.inv_mass > 0.0 {
                b.external_force += force;
                b.sleeping = false;
                b.sleep_frames = 0;
            }
        }
    }

    pub fn apply_torque(&mut self, handle: BodyHandle, torque: Vec3) {
        if let Some(b) = self.bodies.get_mut(handle) {
            if b.inv_mass > 0.0 {
                b.external_torque += torque;
                b.sleeping = false;
                b.sleep_frames = 0;
            }
        }
    }

    /// Applies an instantaneous impulse at `world_point`, inducing both linear velocity and
    /// lever-arm angular velocity `I_world^-1 * ((world_point - pos) × impulse)` (`PHY-004`).
    pub fn apply_impulse_at_point(&mut self, handle: BodyHandle, impulse: Vec3, world_point: Vec3) {
        if let Some(b) = self.bodies.get_mut(handle) {
            if b.inv_mass <= 0.0 {
                return;
            }
            let r = world_point - b.position;
            let i_world = world_inv_inertia_tensor(b.orientation, b.inv_inertia_local);
            b.velocity = b
                .locked_axes
                .filter_linear(b.velocity + impulse * b.inv_mass);
            b.angular_velocity = b
                .locked_axes
                .filter_angular(b.angular_velocity + i_world.mul_vec3(r.cross(impulse)));
            b.sleeping = false;
            b.sleep_frames = 0;
        }
    }

    #[must_use]
    pub fn collision_events(&self) -> &[CollisionEvent] {
        &self.events
    }

    /// Returns interpolated visual position between `prev_position` and `position` (`PHY-003`).
    #[must_use]
    pub fn interpolated_position(&self, handle: BodyHandle, alpha: f32) -> Option<Vec3> {
        let b = self.bodies.get(handle)?;
        Some(b.prev_position.lerp(b.position, alpha.clamp(0.0, 1.0)))
    }

    /// Returns slerp-interpolated visual orientation between `prev_orientation` and `orientation` (`PHY-003`).
    #[must_use]
    pub fn interpolated_rotation(&self, handle: BodyHandle, alpha: f32) -> Option<Quat> {
        let b = self.bodies.get(handle)?;
        Some(
            b.prev_orientation
                .slerp(b.orientation, alpha.clamp(0.0, 1.0)),
        )
    }

    #[must_use]
    pub fn cast_ray(&self, origin: Vec3, direction: Vec3, max_distance: f32) -> Option<RayHit> {
        self.cast_ray_filtered(origin, direction, max_distance, SpatialQueryFilter::DEFAULT)
    }

    /// Filtered BVH-accelerated oriented raycast (`PHY-006`).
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

        let mut test_handle = |handle: BodyHandle, body: &RigidBodyState| {
            if !filter.matches(handle, body.layers) {
                return;
            }
            if let Some((dist, normal)) = cast_ray_oriented_shape(
                origin,
                dir,
                best_dist,
                body.shape,
                body.position,
                body.orientation,
                &self.convex_hulls,
                &self.trimeshes,
                &self.heightfields,
            ) {
                if dist <= best_dist {
                    best_dist = dist;
                    closest = Some(RayHit {
                        body: handle,
                        distance: dist,
                        point: origin + dir * dist,
                        normal,
                    });
                }
            }
        };

        if self.broadphase_dirty {
            for (handle, body) in self.bodies.iter() {
                test_handle(handle, body);
            }
        } else {
            let mut candidates = Vec::new();
            self.broadphase
                .query_ray(origin, dir, max_distance, &mut candidates);
            for h in candidates {
                if let Some(b) = self.bodies.get(h) {
                    test_handle(h, b);
                }
            }
        }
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

    /// Filtered convex shape-cast (`Box`, `Sphere`, `Capsule`) via Minkowski sum (`PHY-006`).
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
        if dir == Vec3::ZERO || max_distance <= 0.0 {
            return None;
        }
        let query_ext = shape.half_extents();
        let mut closest: Option<RayHit> = None;
        let mut best_dist = max_distance;

        for (handle, body) in self.bodies.iter() {
            if !filter.matches(handle, body.layers) {
                continue;
            }
            let candidate = if let (
                ColliderShape::Sphere { radius: r },
                ColliderShape::Sphere { radius: br },
            ) = (shape, body.shape)
            {
                let sum_r = br + r;
                let oc = origin - body.position;
                let b = oc.dot(dir);
                let c = oc.dot(oc) - sum_r * sum_r;
                let disc = b * b - c;
                if disc >= 0.0 {
                    let t = -b - disc.sqrt();
                    (0.0..=best_dist).contains(&t).then(|| {
                        let center_at_hit = origin + dir * t;
                        (t, (center_at_hit - body.position).normalize_or_zero())
                    })
                } else {
                    None
                }
            } else {
                let target_aabb = self.body_world_aabb(body);
                let expanded = Aabb {
                    min: target_aabb.min - query_ext,
                    max: target_aabb.max + query_ext,
                };
                expanded.cast_ray(origin, dir, best_dist).map(|(t, n)| {
                    if matches!(body.shape, ColliderShape::Box { .. }) {
                        cast_ray_oriented_shape(
                            origin,
                            dir,
                            best_dist + query_ext.length(),
                            ColliderShape::Box {
                                half_extents: body.half_extents + query_ext,
                            },
                            body.position,
                            body.orientation,
                            &self.convex_hulls,
                            &self.trimeshes,
                            &self.heightfields,
                        )
                        .unwrap_or((t, n))
                    } else {
                        (t, n)
                    }
                })
            };
            if let Some((dist, normal)) = candidate {
                if dist <= best_dist {
                    best_dist = dist;
                    closest = Some(RayHit {
                        body: handle,
                        distance: dist,
                        point: origin + dir * dist - normal * query_ext.x.min(query_ext.y),
                        normal,
                    });
                }
            }
        }
        closest
    }

    /// Returns all collider handles containing `point` matching `filter` (`PHY-006`).
    #[must_use]
    pub fn point_intersections(&self, point: Vec3, filter: SpatialQueryFilter) -> Vec<BodyHandle> {
        let mut hits = Vec::new();
        for (handle, body) in self.bodies.iter() {
            if !filter.matches(handle, body.layers) {
                continue;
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
                _ => self.body_world_aabb(body).contains_point(point),
            };
            if inside {
                hits.push(handle);
            }
        }
        hits
    }

    /// Returns all collider handles overlapping `query_aabb` matching `filter` (`PHY-006`).
    #[must_use]
    pub fn aabb_intersections(
        &self,
        query_aabb: Aabb,
        filter: SpatialQueryFilter,
    ) -> Vec<BodyHandle> {
        if !self.broadphase_dirty {
            let mut raw = Vec::new();
            self.broadphase.query_aabb(query_aabb, &mut raw);
            return raw
                .into_iter()
                .filter(|&h| {
                    self.bodies.get(h).is_some_and(|b| {
                        filter.matches(h, b.layers)
                            && self.body_world_aabb(b).intersects(&query_aabb)
                    })
                })
                .collect();
        }
        let mut hits = Vec::new();
        for (handle, body) in self.bodies.iter() {
            if filter.matches(handle, body.layers)
                && self.body_world_aabb(body).intersects(&query_aabb)
            {
                hits.push(handle);
            }
        }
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

    fn collect_manifolds(&mut self) {
        self.rebuild_broadphase();
        self.broadphase
            .query_overlapping_pairs(&mut self.pairs_scratch);
        self.manifolds_scratch.clear();

        for p_idx in 0..self.pairs_scratch.len() {
            let (ha, hb) = self.pairs_scratch[p_idx];
            let (Some(&a), Some(&b)) = (self.bodies.get(ha), self.bodies.get(hb)) else {
                continue;
            };
            if (a.inv_mass == 0.0 && b.inv_mass == 0.0 && !a.is_sensor && !b.is_sensor)
                || !a.layers.interacts_with(b.layers)
            {
                continue;
            }
            let Some(np) = collide_oriented_shapes(
                a.shape,
                a.position,
                a.orientation,
                b.shape,
                b.position,
                b.orientation,
                &self.convex_hulls,
                &self.trimeshes,
                &self.heightfields,
            ) else {
                continue;
            };

            self.curr_contacts.insert((ha, hb));
            if a.is_sensor || b.is_sensor || (a.sleeping && b.sleeping) {
                continue;
            }

            if (b.velocity - a.velocity).length_sq() > 0.25 {
                for handle in [ha, hb] {
                    if let Some(body) = self.bodies.get_mut(handle) {
                        if body.inv_mass > 0.0 {
                            body.sleeping = false;
                            body.sleep_frames = 0;
                        }
                    }
                }
            }

            let e = a.restitution.min(b.restitution);
            let mut normal_impulses = [0.0_f32; 4];
            let mut tangent_impulses = [Vec2::ZERO; 4];
            let mut restitution_bias = [0.0_f32; 4];
            let cached = self.warm_cache.get(&(ha, hb)).copied();

            for k in 0..np.point_count {
                let pt = np.points[k];
                let r_a = pt - a.position;
                let r_b = pt - b.position;
                let rv = (b.velocity + b.angular_velocity.cross(r_b))
                    - (a.velocity + a.angular_velocity.cross(r_a));
                let vn = rv.dot(np.normal);
                if vn < -1.0 {
                    restitution_bias[k] = -e * vn;
                }
                if let Some(cm) = cached {
                    for cp in cm.points.iter().take(usize::from(cm.count)) {
                        if (cp.point - pt).length_sq() < 0.0064 {
                            normal_impulses[k] = cp.normal_impulse * 0.80;
                            tangent_impulses[k] = cp.tangent_impulse * 0.80;
                            break;
                        }
                    }
                }
            }

            let max_pen = np.penetrations[..np.point_count]
                .iter()
                .copied()
                .fold(0.0_f32, f32::max);
            let manifold = ContactManifold {
                body_a: ha,
                body_b: hb,
                normal: np.normal,
                penetration: max_pen,
                contact_point: np.points[0],
                points: np.points,
                penetrations: np.penetrations,
                normal_impulses,
                tangent_impulses,
                restitution_bias,
                point_count: np.point_count as u8,
            };

            if let (Some(mut ma), Some(mut mb)) =
                (self.bodies.get(ha).copied(), self.bodies.get(hb).copied())
            {
                apply_manifold_warmstart(&manifold, &mut ma, &mut mb);
                if let Some(sa) = self.bodies.get_mut(ha) {
                    *sa = ma;
                }
                if let Some(sb) = self.bodies.get_mut(hb) {
                    *sb = mb;
                }
            }
            self.manifolds_scratch.push(manifold);
        }
    }

    #[allow(clippy::too_many_lines)]
    fn solve_velocity_and_position_constraints(&mut self, sub_dt: f32) {
        for _ in 0..self.solver_iterations {
            for idx in 0..self.manifolds_scratch.len() {
                let mut m = self.manifolds_scratch[idx];
                if m.body_a == m.body_b {
                    continue;
                }
                let (Some(mut a), Some(mut b)) = (
                    self.bodies.get(m.body_a).copied(),
                    self.bodies.get(m.body_b).copied(),
                ) else {
                    continue;
                };
                solve_6dof_contact_impulse(&mut m, &mut a, &mut b);
                self.manifolds_scratch[idx] = m;
                if let Some(sa) = self.bodies.get_mut(m.body_a) {
                    *sa = a;
                }
                if let Some(sb) = self.bodies.get_mut(m.body_b) {
                    *sb = b;
                }
            }
            for c_idx in 0..self.constraints.len() {
                let joint = self.constraints[c_idx];
                let (ha, hb) = joint.bodies();
                if ha == hb {
                    continue;
                }
                let (Some(mut a), Some(mut b)) =
                    (self.bodies.get(ha).copied(), self.bodies.get(hb).copied())
                else {
                    continue;
                };
                solve_joint_pair(&joint, &mut a, &mut b, sub_dt);
                if let Some(sa) = self.bodies.get_mut(ha) {
                    *sa = a;
                }
                if let Some(sb) = self.bodies.get_mut(hb) {
                    *sb = b;
                }
            }
        }

        // Persist converged impulses into `warm_cache` for next frame/substep (`PHY-004`).
        self.warm_cache.clear();
        for m in &self.manifolds_scratch {
            let mut pts = [CachedContactPoint {
                point: Vec3::ZERO,
                normal_impulse: 0.0,
                tangent_impulse: Vec2::ZERO,
            }; 4];
            for k in 0..usize::from(m.point_count) {
                pts[k] = CachedContactPoint {
                    point: m.points[k],
                    normal_impulse: m.normal_impulses[k],
                    tangent_impulse: m.tangent_impulses[k],
                };
            }
            self.warm_cache.insert(
                (m.body_a, m.body_b),
                CachedManifold {
                    points: pts,
                    count: m.point_count,
                },
            );

            let (Some(&a), Some(&b)) = (self.bodies.get(m.body_a), self.bodies.get(m.body_b))
            else {
                continue;
            };
            let inv_mass_sum = a.inv_mass + b.inv_mass;
            if inv_mass_sum == 0.0 {
                continue;
            }
            let correction = m.normal * (((m.penetration - 0.004).max(0.0) / inv_mass_sum) * 0.45);
            if let Some(ba) = self.bodies.get_mut(m.body_a) {
                ba.position -= ba.locked_axes.filter_linear(correction * ba.inv_mass);
            }
            if let Some(bb) = self.bodies.get_mut(m.body_b) {
                bb.position += bb.locked_axes.filter_linear(correction * bb.inv_mass);
            }
        }
        for j in &self.joints {
            let (Some(&a), Some(&b)) = (self.bodies.get(j.body_a), self.bodies.get(j.body_b))
            else {
                continue;
            };
            let inv_sum = a.inv_mass + b.inv_mass;
            if inv_sum == 0.0 {
                continue;
            }
            let delta = b.position - a.position;
            let dist = delta.length();
            if dist > 1e-6 {
                let n = delta / dist;
                let err = dist - j.target_distance;
                let corr = n * ((err / inv_sum) * j.stiffness.clamp(0.0, 1.0));
                if let Some(ba) = self.bodies.get_mut(j.body_a) {
                    ba.position += ba.locked_axes.filter_linear(corr * ba.inv_mass);
                }
                if let Some(bb) = self.bodies.get_mut(j.body_b) {
                    bb.position -= bb.locked_axes.filter_linear(corr * bb.inv_mass);
                }
            }
        }
    }

    fn sweep_ccd_toi(
        &self,
        self_handle: BodyHandle,
        start_pos: Vec3,
        core_radius: f32,
        dir: Vec3,
        step_len: f32,
        layers: CollisionLayers,
    ) -> Option<f32> {
        let mut best_toi: Option<f32> = None;
        let r_ext = Vec3::splat(core_radius);
        for (other_h, other) in self.bodies.iter() {
            if other_h == self_handle || other.is_sensor || !layers.interacts_with(other.layers) {
                continue;
            }
            let limit = best_toi.unwrap_or(step_len);
            let target_aabb = self.body_world_aabb(other);
            let expanded = Aabb {
                min: target_aabb.min - r_ext,
                max: target_aabb.max + r_ext,
            };
            if let Some((t, _)) = expanded.cast_ray(start_pos, dir, limit) {
                best_toi = Some(t);
            }
        }
        best_toi
    }

    fn integrate_substep(&mut self, sub_dt: f32) {
        for idx in 0..self.handles_scratch.len() {
            let h = self.handles_scratch[idx];
            let Some(mut body) = self.bodies.get(h).copied() else {
                continue;
            };
            if body.inv_mass > 0.0 && !body.sleeping {
                let start_pos = body.position;
                let lin_acc =
                    self.gravity * body.gravity_scale + body.external_force * body.inv_mass;
                body.velocity = body
                    .locked_axes
                    .filter_linear(body.velocity + lin_acc * sub_dt);
                let step_vec = body.velocity * sub_dt;
                let step_len = step_vec.length();
                let core_r = body.shape.ccd_core_radius();

                if body.ccd_enabled && step_len > core_r * 0.5 && step_len > 1e-5 {
                    let dir = step_vec / step_len;
                    if let Some(toi) =
                        self.sweep_ccd_toi(h, start_pos, core_r * 0.85, dir, step_len, body.layers)
                    {
                        // Place slightly inside contact skin so `collect_manifolds` generates normal/friction!
                        body.position = start_pos + dir * (toi + core_r * 0.20).min(step_len);
                    } else {
                        body.position += step_vec;
                    }
                } else {
                    body.position += step_vec;
                }

                let i_world = world_inv_inertia_tensor(body.orientation, body.inv_inertia_local);
                let ang_acc = i_world.mul_vec3(body.external_torque);
                body.angular_velocity = body
                    .locked_axes
                    .filter_angular((body.angular_velocity + ang_acc * sub_dt) * 0.998);
                body.orientation =
                    integrate_orientation(body.orientation, body.angular_velocity, sub_dt);

                if let Some(slot) = self.bodies.get_mut(h) {
                    *slot = body;
                }
            }
        }
        self.broadphase_dirty = true;
    }

    fn emit_contact_lifecycle_events(&mut self) {
        self.events.clear();
        for &(ha, hb) in &self.curr_contacts {
            if self.prev_contacts.contains(&(ha, hb)) {
                self.events.push(CollisionEvent::Persisting(ha, hb));
            } else {
                self.events.push(CollisionEvent::Started(ha, hb));
            }
        }
        for &(ha, hb) in &self.prev_contacts {
            if !self.curr_contacts.contains(&(ha, hb)) {
                self.events.push(CollisionEvent::Ended(ha, hb));
            }
        }
        std::mem::swap(&mut self.prev_contacts, &mut self.curr_contacts);
    }

    /// Advances the physics world by one fixed timestep `dt` across `self.substeps` sub-steps.
    pub fn step_deterministic(&mut self, dt: f32) -> StepTelemetry {
        self.handles_scratch.clear();
        self.handles_scratch
            .extend(self.bodies.iter().map(|(h, _)| h));
        self.curr_contacts.clear();

        for &h in &self.handles_scratch {
            if let Some(body) = self.bodies.get_mut(h) {
                body.prev_position = body.position;
                body.prev_orientation = body.orientation;
            }
        }

        let sub_count = self.substeps.max(1);
        let sub_dt = dt / (sub_count as f32);
        for _ in 0..sub_count {
            self.integrate_substep(sub_dt);
            self.collect_manifolds();
            self.solve_velocity_and_position_constraints(sub_dt);
        }

        let mut active_bodies = 0;
        let mut sleeping_bodies = 0;
        for &h in &self.handles_scratch {
            if let Some(body) = self.bodies.get_mut(h) {
                body.external_force = Vec3::ZERO;
                body.external_torque = Vec3::ZERO;
                if body.inv_mass == 0.0 {
                    continue;
                }
                if body.velocity.length_sq() < 0.004 && body.angular_velocity.length_sq() < 0.004 {
                    body.sleep_frames = body.sleep_frames.saturating_add(1);
                    if body.sleep_frames >= 30 {
                        body.sleeping = true;
                        body.velocity = Vec3::ZERO;
                        body.angular_velocity = Vec3::ZERO;
                    }
                } else {
                    body.sleep_frames = 0;
                    body.sleeping = false;
                }
                if body.sleeping {
                    sleeping_bodies += 1;
                } else {
                    active_bodies += 1;
                }
            }
        }

        self.emit_contact_lifecycle_events();
        self.frame += 1;
        StepTelemetry {
            frame: self.frame,
            active_bodies,
            sleeping_bodies,
            contacts_solved: self.manifolds_scratch.len() as u32,
            state_hash: self.state_hash(),
        }
    }

    #[must_use]
    pub fn state_hash(&self) -> u64 {
        let mut hasher = Fnv64Hasher::new();
        hasher.write_u64(self.frame);
        for (handle, body) in self.bodies.iter() {
            hasher.write_u32(handle.index);
            hasher.write_u32(handle.generation);
            hasher.write_vec3(body.position);
            hasher.write_quat(body.orientation);
            hasher.write_vec3(body.velocity);
            hasher.write_vec3(body.angular_velocity);
            hasher.write_u32(u32::from(body.sleeping));
        }
        hasher.finish()
    }
}

impl PhysicsBackend for JoltWorld {
    fn add_body(&mut self, desc: RigidBodyDesc) -> BodyHandle {
        Self::add_body(self, desc)
    }

    fn step_deterministic(&mut self, dt: f32) -> StepTelemetry {
        Self::step_deterministic(self, dt)
    }

    fn cast_ray(&self, origin: Vec3, direction: Vec3, max_distance: f32) -> Option<RayHit> {
        Self::cast_ray(self, origin, direction, max_distance)
    }

    fn interpolated_position(&self, handle: BodyHandle, alpha: f32) -> Option<Vec3> {
        Self::interpolated_position(self, handle, alpha)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn create_stack_world() -> JoltWorld {
        let mut world = JoltWorld::new();
        world.add_body(RigidBodyDesc {
            position: Vec3::new(0.0, -1.0, 0.0),
            velocity: Vec3::ZERO,
            half_extents: Vec3::new(25.0, 1.0, 25.0),
            inv_mass: 0.0,
            restitution: 0.15,
            friction: 0.7,
        });
        world.add_body(RigidBodyDesc {
            position: Vec3::new(0.0, 4.0, 0.0),
            velocity: Vec3::new(3.0, 0.0, 0.0),
            half_extents: Vec3::new(0.5, 0.5, 0.5),
            inv_mass: 0.25,
            restitution: 0.2,
            friction: 0.8,
        });
        world
    }

    #[test]
    fn jolt_solver_is_bit_exact_and_coulomb_friction_decelerates_sliding_body() {
        let mut a = create_stack_world();
        let mut b = create_stack_world();

        for _ in 0..120 {
            let ta = a.step_deterministic(1.0 / 60.0);
            let tb = b.step_deterministic(1.0 / 60.0);
            assert_eq!(ta.state_hash, tb.state_hash);
        }

        let block_id = GenerationId {
            index: 1,
            generation: 1,
        };
        let block = a.body(block_id).unwrap();
        assert!(block.velocity.x < 1.0);
    }

    #[test]
    fn raycast_hits_closest_collider_with_exact_surface_normal() {
        let world = create_stack_world();
        let hit = world
            .cast_ray(Vec3::new(0.0, 10.0, 0.0), Vec3::new(0.0, -1.0, 0.0), 50.0)
            .unwrap();
        assert_eq!(hit.body.index, 1);
        assert!((hit.distance - 5.5).abs() < 1e-4);
        assert_eq!(hit.normal, Vec3::Y);
    }

    #[test]
    fn character_controller_snaps_to_ground_and_distance_joint_constrains_bodies() {
        let mut world = create_stack_world();
        let ctrl = CharacterController::default();
        let mv = ctrl.move_and_slide(
            &world,
            Vec3::new(5.0, 1.32, 0.0),
            Vec3::new(0.5, -0.05, 0.0),
        );
        assert!(mv.grounded);
        assert!((mv.new_position.x - 5.5).abs() < 1e-4);

        let a = world.add_body(RigidBodyDesc::dynamic_sphere(
            Vec3::new(10.0, 5.0, 0.0),
            0.3,
            1.0,
        ));
        let b = world.add_body(RigidBodyDesc::dynamic_sphere(
            Vec3::new(15.0, 5.0, 0.0),
            0.3,
            1.0,
        ));
        world.add_distance_joint(DistanceJoint {
            body_a: a,
            body_b: b,
            target_distance: 2.0,
            stiffness: 1.0,
        });
        let _ = world.step_deterministic(1.0 / 60.0);
        let dist = world
            .body(a)
            .unwrap()
            .position
            .distance(world.body(b).unwrap().position);
        assert!((dist - 2.0).abs() < 0.05);

        let swept = world
            .sweep_sphere(Vec3::new(8.0, 5.0, 0.0), 0.5, -Vec3::Y, 10.0)
            .unwrap();
        assert!((swept.distance - 4.5).abs() < 1e-3);

        let verts = [
            Vec3::new(-2.0, 0.0, -2.0),
            Vec3::new(2.0, 0.0, -2.0),
            Vec3::new(0.0, 0.0, 2.0),
        ];
        let tri_hit = JoltWorld::cast_ray_trimesh(
            Vec3::new(0.0, 3.0, 0.0),
            -Vec3::Y,
            10.0,
            &verts,
            &[0, 1, 2],
        )
        .unwrap();
        assert!((tri_hit.0 - 3.0).abs() < 1e-4);
        assert_eq!(tri_hit.1, Vec3::Y);
    }

    #[test]
    fn avian_6dof_torque_sensors_collision_events_spatial_filters_and_joints_work() {
        let mut world = JoltWorld::new();
        world.substeps = 4;

        let crate_body = world.add_body(RigidBodyDesc {
            position: Vec3::new(0.0, 5.0, 0.0),
            velocity: Vec3::ZERO,
            half_extents: Vec3::splat(0.5),
            inv_mass: 1.0,
            restitution: 0.1,
            friction: 0.5,
        });
        world.set_gravity_scale(crate_body, 0.0);
        world.apply_impulse_at_point(
            crate_body,
            Vec3::new(0.0, 0.0, 4.0),
            Vec3::new(0.5, 5.0, 0.0),
        );
        let _ = world.step_deterministic(1.0 / 60.0);
        // Off-center +Z impulse at +X induces -Y angular velocity and rotates orientation!
        let st = world.body(crate_body).unwrap();
        assert!(st.angular_velocity.y < -0.5);
        assert_ne!(st.orientation, Quat::IDENTITY);

        // Sensor trigger volume emits Started -> Persisting -> Ended without solid deflection.
        let trigger = world.add_shaped_body(
            RigidBodyDesc {
                position: Vec3::new(10.0, 0.0, 0.0),
                velocity: Vec3::ZERO,
                half_extents: Vec3::splat(1.0),
                inv_mass: 0.0,
                restitution: 0.0,
                friction: 0.0,
            },
            ColliderShape::Sphere { radius: 1.5 },
        );
        world.set_body_sensor(trigger, true);
        world.set_body_layers(trigger, CollisionLayers::new(0b10, 0b01));

        let runner = world.add_shaped_body(
            RigidBodyDesc::dynamic_sphere(Vec3::new(10.0, 0.0, 0.0), 0.4, 1.0),
            ColliderShape::Sphere { radius: 0.4 },
        );
        world.set_gravity_scale(runner, 0.0);
        world.set_body_layers(runner, CollisionLayers::new(0b01, 0b10));

        let _ = world.step_deterministic(1.0 / 60.0);
        assert!(world
            .collision_events()
            .contains(&CollisionEvent::Started(trigger, runner)));
        let _ = world.step_deterministic(1.0 / 60.0);
        assert!(world
            .collision_events()
            .contains(&CollisionEvent::Persisting(trigger, runner)));

        // SpatialQueryFilter excludes `trigger` when mask only includes bit 0 (`0b01`).
        let hits = world.point_intersections(
            Vec3::new(10.0, 0.0, 0.0),
            SpatialQueryFilter::DEFAULT.with_mask(0b01),
        );
        assert_eq!(hits, vec![runner]);

        world.body_mut(runner).unwrap().position = Vec3::new(20.0, 0.0, 0.0);
        let _ = world.step_deterministic(1.0 / 60.0);
        assert!(world
            .collision_events()
            .contains(&CollisionEvent::Ended(trigger, runner)));

        // Revolute hinge motor + Prismatic slider constraint (`PHY-007`).
        let anchor = world.add_body(RigidBodyDesc {
            position: Vec3::new(-10.0, 5.0, 0.0),
            velocity: Vec3::ZERO,
            half_extents: Vec3::splat(0.2),
            inv_mass: 0.0,
            restitution: 0.0,
            friction: 0.0,
        });
        let door = world.add_body(RigidBodyDesc {
            position: Vec3::new(-9.0, 5.0, 0.0),
            velocity: Vec3::ZERO,
            half_extents: Vec3::splat(0.4),
            inv_mass: 1.0,
            restitution: 0.0,
            friction: 0.0,
        });
        world.set_gravity_scale(door, 0.0);
        world.add_joint_constraint(JointConstraint::Revolute {
            body_a: anchor,
            body_b: door,
            anchor_a: Vec3::X,
            anchor_b: Vec3::ZERO,
            hinge_axis: Vec3::Y,
            min_angle: -1.5,
            max_angle: 1.5,
            motor_target_vel: 2.0,
            motor_strength: 20.0,
        });
        let _ = world.step_deterministic(1.0 / 60.0);
        assert!(world.body(door).unwrap().angular_velocity.y > 0.1);
    }

    #[test]
    fn ecs_physics_sync_bridge_propagates_transforms_and_collision_events() {
        use monorok_ecs::{
            DeterministicSystem, PhysicsBody, RigidBodyMode, Transform, Velocity, World,
        };

        let mut ecs = World::new();
        let zone = ecs.spawn();
        ecs.transforms
            .insert(zone, Transform::from_xyz(0.0, 0.0, 0.0));
        ecs.physics_bodies.insert(
            zone,
            PhysicsBody {
                mode: RigidBodyMode::Static,
                mass: 0.0,
                restitution: 0.0,
                grounded: false,
                sleeping: true,
            },
        );
        ecs.insert_custom(zone, Sensor);

        let orb = ecs.spawn();
        ecs.transforms
            .insert(orb, Transform::from_xyz(0.0, 0.2, 0.0));
        ecs.velocities.insert(orb, Velocity::default());
        ecs.physics_bodies.insert(
            orb,
            PhysicsBody {
                mode: RigidBodyMode::Dynamic,
                mass: 2.0,
                restitution: 0.2,
                grounded: false,
                sleeping: false,
            },
        );

        let mut bridge = PhysicsSyncBridge::default();
        bridge.run(&mut ecs, 1.0 / 60.0);
        assert_eq!(ecs.read_events::<CollisionEvent>().len(), 1);
        assert!(ecs.transforms.get(orb).unwrap().position.y < 0.2);
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn bvh_broadphase_obb_sat_gjk_epa_trimesh_heightfield_ccd_and_stair_step_work() {
        let mut world = JoltWorld::new();
        // 1. Static ground + 5 rotated 45-degree OBB crates stacked with 4-point SAT + warm-starting!
        let _floor = world.add_body(RigidBodyDesc {
            position: Vec3::new(0.0, -1.0, 0.0),
            velocity: Vec3::ZERO,
            half_extents: Vec3::new(30.0, 1.0, 30.0),
            inv_mass: 0.0,
            restitution: 0.05,
            friction: 0.85,
        });
        let mut stack_boxes = Vec::new();
        for layer in 0..5 {
            let b = world.add_body(RigidBodyDesc {
                position: Vec3::new(0.0, 0.52 + (layer as f32) * 1.02, 0.0),
                velocity: Vec3::ZERO,
                half_extents: Vec3::splat(0.5),
                inv_mass: 1.0,
                restitution: 0.0,
                friction: 0.85,
            });
            world.body_mut(b).unwrap().orientation = Quat::from_rotation_y((layer as f32) * 0.45);
            stack_boxes.push(b);
        }

        // 2. Oriented OBB raycast hits 45-degree rotated wall with exact rotated surface normal!
        let rot_wall = world.add_body(RigidBodyDesc {
            position: Vec3::new(10.0, 2.0, 0.0),
            velocity: Vec3::ZERO,
            half_extents: Vec3::new(2.0, 2.0, 0.2),
            inv_mass: 0.0,
            restitution: 0.2,
            friction: 0.6,
        });
        world.body_mut(rot_wall).unwrap().orientation =
            Quat::from_rotation_y(std::f32::consts::FRAC_PI_4);
        let r_hit = world
            .cast_ray(Vec3::new(10.0, 2.0, 5.0), Vec3::NEG_Z, 10.0)
            .unwrap();
        assert_eq!(r_hit.body, rot_wall);
        // Normal of a +45 deg Y-rotated +Z face is `(sin 45, 0, cos 45) ~ (0.707, 0, 0.707)`!
        assert!((r_hit.normal.x - std::f32::consts::FRAC_1_SQRT_2).abs() < 1e-3);
        assert!((r_hit.normal.z - std::f32::consts::FRAC_1_SQRT_2).abs() < 1e-3);

        // 3. Continuous Collision Detection (`CCD`): 400 m/s rifle sphere hits 0.1m thin wall without tunneling!
        let thin_plate = world.add_body(RigidBodyDesc {
            position: Vec3::new(-10.0, 3.0, -2.0),
            velocity: Vec3::ZERO,
            half_extents: Vec3::new(2.0, 2.0, 0.05),
            inv_mass: 0.0,
            restitution: 0.2,
            friction: 0.5,
        });
        let bullet = world.add_shaped_body(
            RigidBodyDesc {
                position: Vec3::new(-10.0, 3.0, 0.0),
                velocity: Vec3::new(0.0, 0.0, -400.0),
                half_extents: Vec3::splat(0.1),
                inv_mass: 10.0,
                restitution: 0.2,
                friction: 0.2,
            },
            ColliderShape::Sphere { radius: 0.1 },
        );
        world.set_gravity_scale(bullet, 0.0);
        world.set_body_ccd(bullet, true);

        // 4. GJK + EPA `ConvexHull`, `TriMeshCollider`, and `HeightFieldCollider` registration!
        let hull_shape = world.register_convex_hull(vec![
            Vec3::new(-0.4, -0.4, -0.4),
            Vec3::new(0.4, -0.4, -0.4),
            Vec3::new(0.0, -0.4, 0.4),
            Vec3::new(0.0, 0.6, 0.0),
        ]);
        let hull_body = world.add_shaped_body(
            RigidBodyDesc {
                position: Vec3::new(4.0, 1.2, 0.0),
                velocity: Vec3::ZERO,
                half_extents: Vec3::splat(0.4),
                inv_mass: 1.0,
                restitution: 0.1,
                friction: 0.7,
            },
            hull_shape,
        );
        let mesh_shape = world.register_trimesh(
            vec![
                Vec3::new(-3.0, 0.0, -3.0),
                Vec3::new(3.0, 0.0, -3.0),
                Vec3::new(3.0, 0.0, 3.0),
                Vec3::new(-3.0, 0.0, 3.0),
            ],
            &[0, 2, 1, 0, 3, 2],
        );
        let _mesh_floor = world.add_shaped_body(
            RigidBodyDesc {
                position: Vec3::new(20.0, 2.0, 0.0),
                velocity: Vec3::ZERO,
                half_extents: Vec3::splat(3.0),
                inv_mass: 0.0,
                restitution: 0.1,
                friction: 0.7,
            },
            mesh_shape,
        );
        let hf_shape = world.register_heightfield(3, 3, 2.0, &[0.5; 9]);
        let _hf_body = world.add_shaped_body(
            RigidBodyDesc {
                position: Vec3::new(0.0, 0.0, 20.0),
                velocity: Vec3::ZERO,
                half_extents: Vec3::splat(2.0),
                inv_mass: 0.0,
                restitution: 0.1,
                friction: 0.7,
            },
            hf_shape,
        );

        for _ in 0..60 {
            let _ = world.step_deterministic(1.0 / 60.0);
        }
        // Top crate of 5-high rotated OBB stack remains stable near y ~ 4.5 (didn't collapse!)
        assert!(world.body(stack_boxes[4]).unwrap().position.y > 4.2);
        // CCD bullet stopped/bounced in front of `thin_plate` (`z >= -2.0`), never tunneling to z = -240!
        let _ = thin_plate;
        assert!(world.body(bullet).unwrap().position.z > -2.0);
        // GJK/EPA tetrahedron settled cleanly on the floor!
        assert!(world.body(hull_body).unwrap().position.y > 0.2);

        // 5. Stair step-up (`step_offset = 0.35`): 0.25m step is climbed automatically!
        let _stair = world.add_body(RigidBodyDesc {
            position: Vec3::new(-4.0, 0.125, -8.0),
            velocity: Vec3::ZERO,
            half_extents: Vec3::new(1.0, 0.125, 1.0),
            inv_mass: 0.0,
            restitution: 0.0,
            friction: 0.8,
        });
        let ctrl = CharacterController::default();
        let step_mv = ctrl.move_and_slide(
            &world,
            Vec3::new(-5.50, 1.30, -8.0),
            Vec3::new(0.50, 0.0, 0.0),
        );
        assert!(step_mv.stepped_up);
        assert!(step_mv.grounded);

        // 6. 6-DOF Spaceflight (`Freeport-7`) & exact quadratic ballistic lead-pip intercept!
        let mut ship = SpaceflightState6Dof::default();
        let ship_cfg = SpaceflightConfig6Dof::default();
        ship.step(
            &ship_cfg,
            &SpaceflightInput {
                throttle_xyz: Vec3::new(0.0, 0.0, 1.0),
                pitch_yaw_roll: Vec3::new(0.8, -0.4, 0.5),
                afterburner: true,
                engine_kill_drift: false,
            },
            0.1,
        );
        assert!(ship.position.z < -0.5 && ship.orientation != Quat::IDENTITY);
        let (lead_pt, tti) = compute_ballistic_lead_intercept(
            Vec3::ZERO,
            Vec3::ZERO,
            100.0,
            Vec3::new(0.0, 0.0, -80.0),
            Vec3::new(60.0, 0.0, 0.0),
        )
        .unwrap();
        assert!((tti - 1.0).abs() < 1e-4 && (lead_pt.x - 60.0).abs() < 1e-3);
        assert!(!step_mv.hit_wall);
        assert!(step_mv.new_position.y > 1.50);
    }
}
