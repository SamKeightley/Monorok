#![forbid(unsafe_code)]
//! `monorok-physics`: Deterministic clean-room 6-DOF rigid-body solver (`PHY-001`..`PHY-007`) in Safe Rust.
//!
//! Implements box/sphere/capsule colliders, full 3D rotational inertia & quaternion integration,
//! `CollisionLayers` + `Sensor` triggers + `CollisionEvent`s, filtered `SpatialQuery` casts/overlaps,
//! articulated joints (`Fixed`, `Spherical`, `Revolute`, `Prismatic`), parallel island stepping,
//! character controllers, ECS `PhysicsSyncBridge`, zero steady-state heap allocations, and
//! bit-exact FNV-1a replay digests.

pub mod ballistics;
pub mod bvh;
pub mod character;
pub mod dynamics6dof;
pub mod ecs_sync;
pub mod islands;
pub mod motor_cortex;
pub mod narrowphase;
mod queries;
pub mod ragdoll;
mod snapshot;
pub mod softbody_fracture;
mod solver;
pub mod spaceflight;
pub mod structural_collapse;
pub mod supersonic_crack;
mod types;
pub mod vehicle;

pub use ballistics::{
    BallisticAtmosphere, BallisticFlightState, BallisticProjectileSpec, DragLawModel,
    ExternalBallisticsSolver6Dof, TerminalImpactOutcome,
};
pub use bvh::{closest_point_on_triangle, BvhAabbTree, HeightFieldCollider, TriMeshCollider};
pub use character::{
    CharacterController, CharacterMoveResult, CharacterVirtual, CharacterVirtualMoveResult,
    DistanceJoint,
};
pub use dynamics6dof::{
    compute_local_inv_inertia, integrate_orientation, world_inv_inertia_tensor, CollisionEvent,
    CollisionLayers, JointConstraint, LockedAxes, Mat3, SpatialQueryFilter,
};
pub use ecs_sync::{
    apply_ecs_angular_impulse, apply_ecs_linear_impulse, cast_ecs_ray_distance,
    sweep_ecs_sphere_distance, sync_physics_world_step, sync_physics_world_step_parallel,
    PhysicsBodyLink, PhysicsSyncBridge, Sensor,
};
pub use islands::{
    color_island_manifold_batches, color_island_manifold_batches_dynamic, evaluate_island_sleep,
    IslandBuilder, IslandSleepAction, SimulationIsland,
};
pub use motor_cortex::{
    BipedMotorState, MotorControlCommand, MotorRigConfig, PredictiveMotorCortex,
};
pub use narrowphase::{
    closest_points_segment_segment, CompoundCollider, CompoundSubShape, ConvexHullCollider,
    NarrowphaseManifold,
};
pub use ragdoll::{Ragdoll, RagdollPartDesc};
pub use snapshot::PhysicsSnapshot;
pub use softbody_fracture::{
    fracture_box_voronoi, fracture_convex_voronoi, ClothPatch, RopeChain, SoftBodyObstacle,
    VoronoiFractureShard, XpbdDistanceConstraint,
};
pub use spaceflight::{
    compute_ballistic_lead_intercept, SpaceflightConfig6Dof, SpaceflightInput, SpaceflightState6Dof,
};
pub use structural_collapse::{
    CollapseEvaluationReport, StructuralCreakEvent, StructuralEquilibriumGraph, StructuralMember,
};
pub use supersonic_crack::{AcousticShooterFix, AcousticShotArrival, SupersonicCrackBoomWavefront};
pub use types::*;
pub use vehicle::{
    VehicleConstraint, VehicleControlInput, VehicleDriveMode, WheelSettings, WheelState,
};

#[cfg(not(test))]
use types::CachedManifold;
pub(crate) use types::{quat_is_finite, safe_clamp, sanitize_collider_shape, vec3_is_finite};
#[cfg(test)]
pub(crate) use types::{CachedContactPoint, CachedManifold};

use std::sync::Arc;

use monorok_core::{Arena, Quat, Vec3};

use dynamics6dof::{JointLambdaState, JointRestFrame};
#[cfg(test)]
use narrowphase::collide_oriented_shapes;
use narrowphase::{
    cast_ray_oriented_shape, collide_oriented_shapes_multi, compute_world_aabb,
    NarrowphaseManifoldList,
};

/// Deterministic Safe Rust 6-DOF physics world (`monorok-physics`) with dual `NonMoving`/`Moving`
/// broadphase BVHs, `IslandBuilder` connected-component sleeping & parallel solving, multi-point
/// warm-started Sequential Impulses + split-impulse `NGS` position solver, `Compound`/`Cylinder`
/// shapes, `CharacterVirtual`, `VehicleConstraint`, and `Ragdoll` (`PHY-001`..`PHY-007`).
#[derive(Clone, Debug)]
pub struct PhysicsWorld {
    pub frame: u64,
    pub gravity: Vec3,
    pub solver_iterations: usize,
    pub position_iterations: usize,
    pub substeps: usize,
    pub sleep_frames_threshold: u16,
    /// When `false`, skips per-step `O(N_bodies)` FNV-1a world hashing in [`Self::step_deterministic`]
    /// and [`Self::step_deterministic_parallel`] when deterministic replay audit hashes are unused.
    pub compute_state_hash: bool,
    bodies: Arena<RigidBodyState>,
    convex_hulls: Arc<Vec<ConvexHullCollider>>,
    compounds: Arc<Vec<CompoundCollider>>,
    trimeshes: Arc<Vec<TriMeshCollider>>,
    heightfields: Arc<Vec<HeightFieldCollider>>,
    non_moving_broadphase: BvhAabbTree,
    moving_broadphase: BvhAabbTree,
    non_moving_dirty: bool,
    moving_dirty: bool,
    static_bvh_rebuilds: u64,
    persistent_manifold_hits: u64,
    island_builder: IslandBuilder,
    last_island_count: u32,
    bvh_entries_scratch: Vec<(BodyHandle, Aabb)>,
    dynamic_handles_scratch: Vec<BodyHandle>,
    pairs_scratch: Vec<(BodyHandle, BodyHandle)>,
    warm_cache: Vec<((BodyHandle, BodyHandle), CachedManifold)>,
    warm_cache_next: Vec<((BodyHandle, BodyHandle), CachedManifold)>,
    warm_hash_slots: Vec<(u32, (BodyHandle, BodyHandle), usize)>,
    warm_hash_gen: u32,
    constraints: Vec<JointConstraint>,
    constraint_rest_frames: Vec<JointRestFrame>,
    joint_lambdas_scratch: Vec<JointLambdaState>,
    disabled_collision_pairs: Vec<(BodyHandle, BodyHandle)>,
    depen_candidates_scratch: Vec<BodyHandle>,
    handles_scratch: Vec<BodyHandle>,
    manifolds_scratch: Vec<ContactManifold>,
    solver_bodies_scratch: Vec<RigidBodyState>,
    solver_inv_inertias_scratch: Vec<Mat3>,
    solver_handles_scratch: Vec<BodyHandle>,
    par_manifolds_scratch: Vec<(usize, ContactManifold, usize, usize)>,
    par_joints_scratch: Vec<(usize, usize, usize)>,
    par_island_ranges: Vec<(usize, usize, usize, usize, usize, usize, usize)>,
    narrowphase_hits_scratch: Vec<NarrowphaseManifoldList>,
    color_edges_scratch: Vec<(usize, usize, usize)>,
    color_masks_scratch: Vec<u64>,
    color_batches_scratch: Vec<Vec<usize>>,
    color_batch_jobs_scratch: Vec<solver::ColorBatchContactJob>,
    solver_slot_map: Vec<u32>,
    solver_slot_gen: Vec<u32>,
    grounded_flags: Vec<u32>,
    grounded_gen: u32,
    prev_contacts: Vec<(BodyHandle, BodyHandle)>,
    curr_contacts: Vec<(BodyHandle, BodyHandle)>,
    events: Vec<CollisionEvent>,
    pub(crate) ecs_entity_links: Vec<(monorok_ecs::Entity, BodyHandle)>,
    pub(crate) kinematic_prev_poses_scratch: Vec<(BodyHandle, Vec3, Quat)>,
    pub(crate) ecs_sync_orphans_scratch: Vec<(monorok_ecs::Entity, BodyHandle)>,
    pub(crate) ecs_sync_stale_handles_scratch: Vec<BodyHandle>,
    pub(crate) ecs_sync_unlink_scratch: Vec<monorok_ecs::Entity>,
    pub(crate) ecs_sync_pending_scratch:
        Vec<(monorok_ecs::Entity, monorok_ecs::RigidBodyMode, f32, f32)>,
    pub(crate) ecs_sync_linked_scratch: Vec<(monorok_ecs::Entity, BodyHandle)>,
    pub(crate) ecs_sync_tracked: Vec<(u32, u32, BodyHandle)>,
    pub(crate) ecs_sync_seen_stamp: u32,
}

impl Default for PhysicsWorld {
    fn default() -> Self {
        Self::new()
    }
}

impl PhysicsWorld {
    #[must_use]
    pub fn new() -> Self {
        Self {
            frame: 0,
            gravity: Vec3::new(0.0, -9.81, 0.0),
            solver_iterations: 10,
            position_iterations: 4,
            substeps: 1,
            sleep_frames_threshold: 30,
            compute_state_hash: true,
            bodies: Arena::new(),
            convex_hulls: Arc::new(Vec::new()),
            compounds: Arc::new(Vec::new()),
            trimeshes: Arc::new(Vec::new()),
            heightfields: Arc::new(Vec::new()),
            non_moving_broadphase: BvhAabbTree::new(),
            moving_broadphase: BvhAabbTree::new(),
            non_moving_dirty: false,
            moving_dirty: false,
            static_bvh_rebuilds: 0,
            persistent_manifold_hits: 0,
            island_builder: IslandBuilder::new(),
            last_island_count: 0,
            bvh_entries_scratch: Vec::with_capacity(128),
            dynamic_handles_scratch: Vec::with_capacity(64),
            pairs_scratch: Vec::with_capacity(128),
            warm_cache: Vec::with_capacity(64),
            warm_cache_next: Vec::with_capacity(64),
            warm_hash_slots: vec![
                (
                    0,
                    (
                        BodyHandle {
                            index: 0,
                            generation: 0
                        },
                        BodyHandle {
                            index: 0,
                            generation: 0
                        }
                    ),
                    0
                );
                256
            ],
            warm_hash_gen: 1,
            constraints: Vec::new(),
            constraint_rest_frames: Vec::new(),
            joint_lambdas_scratch: Vec::with_capacity(32),
            disabled_collision_pairs: Vec::new(),
            depen_candidates_scratch: Vec::with_capacity(32),
            handles_scratch: Vec::with_capacity(64),
            manifolds_scratch: Vec::with_capacity(64),
            solver_bodies_scratch: Vec::with_capacity(64),
            solver_inv_inertias_scratch: Vec::with_capacity(64),
            solver_handles_scratch: Vec::with_capacity(64),
            par_manifolds_scratch: Vec::with_capacity(64),
            par_joints_scratch: Vec::with_capacity(32),
            par_island_ranges: Vec::with_capacity(16),
            narrowphase_hits_scratch: Vec::with_capacity(128),
            color_edges_scratch: Vec::new(),
            color_masks_scratch: Vec::new(),
            color_batches_scratch: Vec::new(),
            color_batch_jobs_scratch: Vec::new(),
            solver_slot_map: Vec::new(),
            solver_slot_gen: Vec::new(),
            grounded_flags: Vec::new(),
            grounded_gen: 1,
            prev_contacts: Vec::with_capacity(64),
            curr_contacts: Vec::with_capacity(64),
            events: Vec::new(),
            ecs_entity_links: Vec::new(),
            kinematic_prev_poses_scratch: Vec::with_capacity(16),
            ecs_sync_orphans_scratch: Vec::with_capacity(16),
            ecs_sync_stale_handles_scratch: Vec::with_capacity(16),
            ecs_sync_unlink_scratch: Vec::with_capacity(16),
            ecs_sync_pending_scratch: Vec::with_capacity(16),
            ecs_sync_linked_scratch: Vec::with_capacity(64),
            ecs_sync_tracked: Vec::new(),
            ecs_sync_seen_stamp: 1,
        }
    }

    /// Applies a world-space angular torque impulse to `handle` through its world inverse inertia tensor,
    /// respecting `locked_axes` and waking the body.
    pub fn apply_angular_impulse(&mut self, handle: BodyHandle, torque_impulse: Vec3) -> bool {
        if !vec3_is_finite(torque_impulse) {
            return false;
        }
        let Some(b) = self.bodies.get_mut(handle) else {
            return false;
        };
        if b.inv_mass <= 0.0 {
            return false;
        }
        let iw = world_inv_inertia_tensor(b.orientation, b.inv_inertia_local);
        b.angular_velocity = b
            .locked_axes
            .filter_angular(b.angular_velocity + iw.mul_vec3(torque_impulse));
        b.sleeping = false;
        b.sleep_frames = 0;
        true
    }

    #[must_use]
    pub const fn last_island_count(&self) -> u32 {
        self.last_island_count
    }

    #[must_use]
    pub const fn static_broadphase_rebuilds(&self) -> u64 {
        self.static_bvh_rebuilds
    }

    /// Cumulative count of contact points warm-started or retained via local-space persistent
    /// manifold anchor reprojection (`PHY-004`).
    #[must_use]
    pub const fn persistent_manifold_hits(&self) -> u64 {
        self.persistent_manifold_hits
    }

    /// Counts all currently alive dynamic rigid bodies (`inv_mass > 0.0`).
    #[must_use]
    pub fn dynamic_body_count(&self) -> usize {
        self.bodies.iter().filter(|(_, b)| b.inv_mass > 0.0).count()
    }

    /// Registers a multi-part [`CompoundCollider`] (`PHY-001`).
    pub fn register_compound(&mut self, children: Vec<CompoundSubShape>) -> ColliderShape {
        let compound_id = self.compounds.len() as u32;
        let comp = CompoundCollider::new_with_hulls(children, &self.convex_hulls);
        Arc::make_mut(&mut self.compounds).push(comp);
        ColliderShape::Compound { compound_id }
    }

    /// Registers a convex polyhedral hull collider and returns its `ColliderShape::ConvexHull` (`PHY-001`).
    pub fn register_convex_hull(&mut self, points: Vec<Vec3>) -> ColliderShape {
        let hull_id = self.convex_hulls.len() as u32;
        Arc::make_mut(&mut self.convex_hulls).push(ConvexHullCollider::new(points));
        ColliderShape::ConvexHull { hull_id }
    }

    /// Registers a BVH-accelerated static triangle mesh collider and returns its `ColliderShape::TriMesh` (`PHY-001`).
    pub fn register_trimesh(&mut self, vertices: Vec<Vec3>, indices: &[u32]) -> ColliderShape {
        let mesh_id = self.trimeshes.len() as u32;
        Arc::make_mut(&mut self.trimeshes).push(TriMeshCollider::build(vertices, indices));
        ColliderShape::TriMesh { mesh_id }
    }

    /// Registers a single-sided BVH-accelerated static triangle mesh collider (`PHY-001`) whose
    /// front face follows CCW winding `(v1 - v0) × (v2 - v0)` without backside pull.
    pub fn register_single_sided_trimesh(
        &mut self,
        vertices: Vec<Vec3>,
        indices: &[u32],
    ) -> ColliderShape {
        let mesh_id = self.trimeshes.len() as u32;
        Arc::make_mut(&mut self.trimeshes)
            .push(TriMeshCollider::build_single_sided(vertices, indices));
        ColliderShape::TriMesh { mesh_id }
    }

    /// Returns `true` if `handle` had an upward-supporting contact (`normal.y > 0.5`) during the
    /// most recent simulation step (`O(1)` lookup).
    #[must_use]
    pub fn is_body_grounded(&self, handle: BodyHandle) -> bool {
        if self.bodies.get(handle).is_none() {
            return false;
        }
        self.grounded_flags
            .get(handle.index as usize)
            .is_some_and(|&stamp| stamp == self.grounded_gen)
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
        Arc::make_mut(&mut self.heightfields)
            .push(HeightFieldCollider::new(cols, rows, cell_size, heights));
        ColliderShape::HeightField { field_id }
    }

    /// Returns `true` if `self` and `other` share the exact same `Arc` static collider storage
    /// (`O(1)` `RefCount` fork verification).
    #[cfg(test)]
    #[must_use]
    pub(crate) fn shares_static_colliders_with(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.convex_hulls, &other.convex_hulls)
            && Arc::ptr_eq(&self.compounds, &other.compounds)
            && Arc::ptr_eq(&self.trimeshes, &other.trimeshes)
            && Arc::ptr_eq(&self.heightfields, &other.heightfields)
    }

    /// Returns the exact local-space AABB half-extents for any [`ColliderShape`], resolving
    /// registered `ConvexHull`, `Compound`, `TriMesh`, and `HeightField` bounds.
    #[must_use]
    pub fn shape_half_extents(&self, shape: ColliderShape) -> Vec3 {
        match shape {
            ColliderShape::ConvexHull { hull_id } => {
                self.convex_hulls.get(hull_id as usize).map_or_else(
                    || shape.half_extents(),
                    |h| {
                        let lb = h.local_bounds();
                        (lb.max - lb.min) * 0.5
                    },
                )
            }
            ColliderShape::Compound { compound_id } => {
                self.compounds.get(compound_id as usize).map_or_else(
                    || shape.half_extents(),
                    |c| {
                        let lb = c.local_bounds();
                        (lb.max - lb.min) * 0.5
                    },
                )
            }
            ColliderShape::TriMesh { mesh_id } => self.trimeshes.get(mesh_id as usize).map_or_else(
                || shape.half_extents(),
                |m| {
                    let lb = m.local_bounds();
                    (lb.max - lb.min) * 0.5
                },
            ),
            ColliderShape::HeightField { field_id } => {
                self.heightfields.get(field_id as usize).map_or_else(
                    || shape.half_extents(),
                    |hf| {
                        let lb = hf.local_bounds();
                        (lb.max - lb.min) * 0.5
                    },
                )
            }
            _ => shape.half_extents(),
        }
    }

    /// Returns the precomputed bounding sphere radius for any [`ColliderShape`], resolving
    /// registered `ConvexHull`, `Compound`, `TriMesh`, and `HeightField` geometry.
    #[must_use]
    pub fn shape_bounding_radius(&self, shape: ColliderShape) -> f32 {
        match shape {
            ColliderShape::ConvexHull { hull_id } => self
                .convex_hulls
                .get(hull_id as usize)
                .map_or(0.5, ConvexHullCollider::bounding_radius),
            ColliderShape::Compound { compound_id } => self
                .compounds
                .get(compound_id as usize)
                .map_or(0.5, CompoundCollider::bounding_radius),
            ColliderShape::TriMesh { mesh_id } => self
                .trimeshes
                .get(mesh_id as usize)
                .map_or(0.5, TriMeshCollider::bounding_radius),
            ColliderShape::HeightField { field_id } => self
                .heightfields
                .get(field_id as usize)
                .map_or(0.5, HeightFieldCollider::bounding_radius),
            _ => shape.bounding_radius(),
        }
    }

    /// Returns the precomputed inner CCD core radius for any [`ColliderShape`].
    #[must_use]
    pub fn shape_ccd_core_radius(&self, shape: ColliderShape) -> f32 {
        match shape {
            ColliderShape::ConvexHull { hull_id } => self
                .convex_hulls
                .get(hull_id as usize)
                .map_or(0.25, ConvexHullCollider::ccd_core_radius),
            ColliderShape::Compound { compound_id } => self
                .compounds
                .get(compound_id as usize)
                .map_or(0.25, CompoundCollider::ccd_core_radius),
            _ => shape.ccd_core_radius(),
        }
    }

    /// Computes the local diagonal inverse inertia tensor `(1/Ix, 1/Iy, 1/Iz)` for `shape`,
    /// resolving registered `ConvexHull` and `Compound` geometry.
    #[must_use]
    pub fn compute_shape_local_inv_inertia(&self, shape: ColliderShape, inv_mass: f32) -> Vec3 {
        match shape {
            ColliderShape::Compound { compound_id } => {
                self.compounds.get(compound_id as usize).map_or_else(
                    || compute_local_inv_inertia(shape, inv_mass),
                    |c| c.compute_local_inv_inertia_with_hulls(inv_mass, &self.convex_hulls),
                )
            }
            ColliderShape::ConvexHull { hull_id } => {
                self.convex_hulls.get(hull_id as usize).map_or_else(
                    || compute_local_inv_inertia(shape, inv_mass),
                    |h| h.compute_local_inv_inertia(inv_mass),
                )
            }
            _ => compute_local_inv_inertia(shape, inv_mass),
        }
    }

    #[inline]
    fn shape_support_extent(&self, shape: ColliderShape, dir: Vec3) -> f32 {
        match shape {
            ColliderShape::Sphere { radius } => radius,
            ColliderShape::Box { half_extents } => {
                dir.x.abs() * half_extents.x
                    + dir.y.abs() * half_extents.y
                    + dir.z.abs() * half_extents.z
            }
            ColliderShape::Capsule {
                half_height,
                radius,
            } => dir.y.abs() * half_height + radius,
            ColliderShape::Cylinder {
                half_height,
                radius,
            } => dir.y.abs() * half_height + radius * dir.x.hypot(dir.z),
            ColliderShape::ConvexHull { hull_id } => {
                self.convex_hulls.get(hull_id as usize).map_or(0.5, |h| {
                    h.support_world(Vec3::ZERO, Quat::IDENTITY, dir)
                        .dot(dir)
                        .max(0.0)
                })
            }
            ColliderShape::Compound { .. }
            | ColliderShape::TriMesh { .. }
            | ColliderShape::HeightField { .. } => {
                let he = self.shape_half_extents(shape);
                dir.x.abs() * he.x + dir.y.abs() * he.y + dir.z.abs() * he.z
            }
        }
    }

    #[must_use]
    pub fn body_world_aabb(&self, body: &RigidBodyState) -> Aabb {
        self.shape_world_aabb(body.shape, body.position, body.orientation)
    }

    fn shape_world_aabb(&self, shape: ColliderShape, pos: Vec3, rot: Quat) -> Aabb {
        if let ColliderShape::Compound { compound_id } = shape {
            if let Some(comp) = self.compounds.get(compound_id as usize) {
                let lb = comp.local_bounds();
                let lc = lb.center();
                let le = (lb.max - lb.min) * 0.5;
                let ax = (rot * Vec3::X).abs();
                let ay = (rot * Vec3::Y).abs();
                let az = (rot * Vec3::Z).abs();
                return Aabb::from_center_extents(
                    pos + rot * lc,
                    ax * le.x + ay * le.y + az * le.z,
                );
            }
        }
        compute_world_aabb(
            shape,
            pos,
            rot,
            &self.convex_hulls,
            &self.trimeshes,
            &self.heightfields,
        )
    }

    fn cast_ray_shape_full(
        &self,
        origin: Vec3,
        dir: Vec3,
        max_t: f32,
        shape: ColliderShape,
        pos: Vec3,
        rot: Quat,
    ) -> Option<(f32, Vec3)> {
        if let ColliderShape::Compound { compound_id } = shape {
            let comp = self.compounds.get(compound_id as usize)?;
            let mut best: Option<(f32, Vec3)> = None;
            let mut limit = max_t;
            for child in &comp.children {
                let cp = pos + rot * child.local_position;
                let cr = (rot * child.local_rotation).normalize();
                if let Some((t, n)) = cast_ray_oriented_shape(
                    origin,
                    dir,
                    limit,
                    child.shape,
                    cp,
                    cr,
                    &self.convex_hulls,
                    &self.trimeshes,
                    &self.heightfields,
                ) {
                    limit = t;
                    best = Some((t, n));
                }
            }
            return best;
        }
        cast_ray_oriented_shape(
            origin,
            dir,
            max_t,
            shape,
            pos,
            rot,
            &self.convex_hulls,
            &self.trimeshes,
            &self.heightfields,
        )
    }

    pub(crate) fn collide_shapes_full_multi(
        &self,
        shape_a: ColliderShape,
        pos_a: Vec3,
        rot_a: Quat,
        shape_b: ColliderShape,
        pos_b: Vec3,
        rot_b: Quat,
    ) -> NarrowphaseManifoldList {
        match (shape_a, shape_b) {
            (ColliderShape::Compound { compound_id }, other) => {
                let Some(comp) = self.compounds.get(compound_id as usize) else {
                    return NarrowphaseManifoldList::new();
                };
                let mut out = NarrowphaseManifoldList::new();
                for child in &comp.children {
                    let cp = pos_a + rot_a * child.local_position;
                    let cr = (rot_a * child.local_rotation).normalize();
                    let child_hits =
                        self.collide_shapes_full_multi(child.shape, cp, cr, other, pos_b, rot_b);
                    for &m in child_hits.as_slice() {
                        out.push_clustered(m);
                    }
                }
                out
            }
            (other, ColliderShape::Compound { compound_id }) => self
                .collide_shapes_full_multi(
                    ColliderShape::Compound { compound_id },
                    pos_b,
                    rot_b,
                    other,
                    pos_a,
                    rot_a,
                )
                .flipped(),
            _ => collide_oriented_shapes_multi(
                shape_a,
                pos_a,
                rot_a,
                shape_b,
                pos_b,
                rot_b,
                &self.convex_hulls,
                &self.trimeshes,
                &self.heightfields,
            ),
        }
    }

    fn collide_shapes_full(
        &self,
        shape_a: ColliderShape,
        pos_a: Vec3,
        rot_a: Quat,
        shape_b: ColliderShape,
        pos_b: Vec3,
        rot_b: Quat,
    ) -> Option<NarrowphaseManifold> {
        self.collide_shapes_full_multi(shape_a, pos_a, rot_a, shape_b, pos_b, rot_b)
            .first()
    }

    /// Updates Dual `BroadPhase` (`NonMoving` static BVH rebuilt ONLY when static geometry
    /// changes; `Moving` dynamic BVH incrementally refit against fat AABBs without reallocating).
    pub fn rebuild_broadphase(&mut self) {
        if self.non_moving_dirty {
            self.bvh_entries_scratch.clear();
            for (h, b) in self.bodies.iter() {
                if b.inv_mass == 0.0 {
                    self.bvh_entries_scratch
                        .push((h, self.body_world_aabb(b).expanded(0.02)));
                }
            }
            if self
                .non_moving_broadphase
                .update_or_rebuild(&self.bvh_entries_scratch)
            {
                self.static_bvh_rebuilds += 1;
            }
            self.non_moving_dirty = false;
        }
        if self.moving_dirty {
            self.bvh_entries_scratch.clear();
            for (h, b) in self.bodies.iter() {
                if b.inv_mass > 0.0 {
                    self.bvh_entries_scratch
                        .push((h, self.body_world_aabb(b).expanded(0.02)));
                }
            }
            self.moving_broadphase
                .update_or_rebuild(&self.bvh_entries_scratch);
            self.moving_dirty = false;
        }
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
        let shape = sanitize_collider_shape(shape);
        let inv_mass = if desc.inv_mass.is_finite() {
            desc.inv_mass.max(0.0)
        } else {
            0.0
        };
        let is_static = inv_mass == 0.0;
        let half_extents = self.shape_half_extents(shape);
        let inv_inertia_local = self.compute_shape_local_inv_inertia(shape, inv_mass);
        let handle = self.bodies.insert(RigidBodyState {
            prev_position: desc.position,
            position: desc.position,
            prev_orientation: Quat::IDENTITY,
            orientation: Quat::IDENTITY,
            velocity: if is_static { Vec3::ZERO } else { desc.velocity },
            angular_velocity: Vec3::ZERO,
            inv_inertia_local,
            shape,
            half_extents,
            inv_mass,
            gravity_scale: 1.0,
            restitution: safe_clamp(desc.restitution, 0.0, 1.0),
            friction: safe_clamp(desc.friction, 0.0, 1.0),
            locked_axes: LockedAxes::NONE,
            external_force: Vec3::ZERO,
            external_torque: Vec3::ZERO,
            is_sensor: false,
            ccd_enabled: false,
            layers: CollisionLayers::DEFAULT,
            sleeping: is_static,
            sleep_frames: if is_static { 60 } else { 0 },
        });
        if is_static {
            self.non_moving_dirty = true;
        } else {
            self.moving_dirty = true;
        }
        handle
    }

    pub fn set_body_ccd(&mut self, handle: BodyHandle, enabled: bool) {
        if let Some(b) = self.bodies.get_mut(handle) {
            b.ccd_enabled = enabled;
        }
    }

    /// Updates a body's inverse mass, recomputes its local inverse inertia tensor for its shape,
    /// and dirties both broadphase BVHs whenever the body transitions between static
    /// (`inv_mass == 0.0`) and dynamic (`inv_mass > 0.0`).
    pub fn set_body_inv_mass(&mut self, handle: BodyHandle, inv_mass: f32) {
        let clamped = if inv_mass.is_finite() {
            inv_mass.max(0.0)
        } else {
            0.0
        };
        let Some((was_static, shape)) = self
            .bodies
            .get(handle)
            .map(|b| (b.inv_mass == 0.0, b.shape))
        else {
            return;
        };
        let now_static = clamped == 0.0;
        let new_inv_inertia = self.compute_shape_local_inv_inertia(shape, clamped);
        if let Some(b) = self.bodies.get_mut(handle) {
            b.inv_mass = clamped;
            b.inv_inertia_local = new_inv_inertia;
            if now_static {
                b.velocity = Vec3::ZERO;
                b.angular_velocity = Vec3::ZERO;
                b.sleeping = true;
            } else {
                b.sleeping = false;
                b.sleep_frames = 0;
            }
        }
        if was_static != now_static {
            self.non_moving_dirty = true;
            self.moving_dirty = true;
        } else if now_static {
            self.non_moving_dirty = true;
        } else {
            self.moving_dirty = true;
        }
    }

    #[inline]
    fn canonical_pair(a: BodyHandle, b: BodyHandle) -> (BodyHandle, BodyHandle) {
        if (a.index, a.generation) <= (b.index, b.generation) {
            (a, b)
        } else {
            (b, a)
        }
    }

    /// Suppresses narrowphase collision detection between `a` and `b` (e.g. adjacent ragdoll limbs).
    pub fn disable_collision_pair(&mut self, a: BodyHandle, b: BodyHandle) {
        if a == b {
            return;
        }
        let key = Self::canonical_pair(a, b);
        if let Err(pos) = self.disabled_collision_pairs.binary_search(&key) {
            self.disabled_collision_pairs.insert(pos, key);
        }
    }

    /// Re-enables narrowphase collision detection between `a` and `b`.
    pub fn enable_collision_pair(&mut self, a: BodyHandle, b: BodyHandle) {
        let key = Self::canonical_pair(a, b);
        if let Ok(pos) = self.disabled_collision_pairs.binary_search(&key) {
            self.disabled_collision_pairs.remove(pos);
        }
    }

    #[must_use]
    pub fn is_collision_pair_disabled(&self, a: BodyHandle, b: BodyHandle) -> bool {
        if self.disabled_collision_pairs.is_empty() {
            return false;
        }
        let key = Self::canonical_pair(a, b);
        self.disabled_collision_pairs.binary_search(&key).is_ok()
    }

    pub fn add_distance_joint(&mut self, joint: DistanceJoint) {
        let d = joint.target_distance.max(0.0);
        self.add_joint_constraint(JointConstraint::Distance {
            body_a: joint.body_a,
            body_b: joint.body_b,
            anchor_a: Vec3::ZERO,
            anchor_b: Vec3::ZERO,
            min_distance: d,
            max_distance: d,
            stiffness: joint.stiffness,
        });
    }

    pub fn add_joint_constraint(&mut self, constraint: JointConstraint) {
        let (ha, hb) = constraint.bodies();
        let (q_ref, anchor_a) = match (self.bodies.get(ha), self.bodies.get(hb)) {
            (Some(a), Some(b)) => {
                let q = (a.orientation.conjugate() * b.orientation).normalize();
                let a_off = if let JointConstraint::Prismatic { slider_axis, .. } = constraint {
                    let axis_l = slider_axis.normalize_or_zero();
                    let d0_local = a.orientation.conjugate() * (b.position - a.position);
                    if axis_l == Vec3::ZERO {
                        Vec3::ZERO
                    } else {
                        d0_local - axis_l * d0_local.dot(axis_l)
                    }
                } else {
                    Vec3::ZERO
                };
                (q, a_off)
            }
            _ => (Quat::IDENTITY, Vec3::ZERO),
        };
        self.constraints.push(constraint);
        self.constraint_rest_frames.push(JointRestFrame {
            q_ref,
            anchor_a,
            anchor_b: Vec3::ZERO,
            continuous_angle: 0.0,
        });
    }

    /// Registers a [`JointConstraint`] with explicit local rest anchors (for [`JointConstraint::Prismatic`])
    /// and an optional explicit rest relative orientation `q_ref` (`q_a0^-1 * q_b0`).
    pub fn add_joint_constraint_with_anchors(
        &mut self,
        constraint: JointConstraint,
        anchor_a: Vec3,
        anchor_b: Vec3,
        q_ref: Option<Quat>,
    ) {
        let (ha, hb) = constraint.bodies();
        let rest_q = q_ref.unwrap_or_else(|| match (self.bodies.get(ha), self.bodies.get(hb)) {
            (Some(a), Some(b)) => (a.orientation.conjugate() * b.orientation).normalize(),
            _ => Quat::IDENTITY,
        });
        self.constraints.push(constraint);
        self.constraint_rest_frames.push(JointRestFrame {
            q_ref: rest_q.normalize(),
            anchor_a,
            anchor_b,
            continuous_angle: 0.0,
        });
    }

    #[must_use]
    pub fn body(&self, handle: BodyHandle) -> Option<&RigidBodyState> {
        self.bodies.get(handle)
    }

    /// Iterates all active `(BodyHandle, &RigidBodyState)` pairs in canonical arena order.
    pub fn iter_bodies(&self) -> impl Iterator<Item = (BodyHandle, &RigidBodyState)> {
        self.bodies.iter()
    }

    /// Removes `handle` and any joints, disabled collision pairs, or warm-start contacts
    /// referencing it from the simulation (`PHY-001`, `PHY-009`).
    pub fn remove_body(&mut self, handle: BodyHandle) -> bool {
        let Some(removed) = self.bodies.remove(handle) else {
            return false;
        };
        if removed.inv_mass == 0.0 {
            self.non_moving_dirty = true;
        } else {
            self.moving_dirty = true;
        }
        let mut write = 0usize;
        for read in 0..self.constraints.len() {
            let (a, b) = self.constraints[read].bodies();
            if a != handle && b != handle {
                if write != read {
                    self.constraints[write] = self.constraints[read];
                    if read < self.constraint_rest_frames.len() {
                        self.constraint_rest_frames[write] = self.constraint_rest_frames[read];
                    }
                }
                write += 1;
            }
        }
        self.constraints.truncate(write);
        self.constraint_rest_frames.truncate(write);
        self.disabled_collision_pairs
            .retain(|&(a, b)| a != handle && b != handle);
        let prev_warm_len = self.warm_cache.len();
        self.warm_cache
            .retain(|&((a, b), _)| a != handle && b != handle);
        if self.warm_cache.len() != prev_warm_len {
            self.rebuild_warm_hash_index();
        }
        self.prev_contacts
            .retain(|&(a, b)| a != handle && b != handle);
        self.ecs_entity_links.retain(|&(_, h)| h != handle);
        true
    }

    /// Returns a mutable reference to `handle`, marking its broadphase tree dirty.
    ///
    /// Note: to transition a body between static (`inv_mass == 0.0`) and dynamic (`inv_mass > 0.0`),
    /// prefer [`Self::set_body_inv_mass`] so both broadphase BVHs and local inertia are updated.
    #[must_use]
    pub fn body_mut(&mut self, handle: BodyHandle) -> Option<&mut RigidBodyState> {
        if let Some(b) = self.bodies.get(handle) {
            if b.inv_mass == 0.0 {
                self.non_moving_dirty = true;
                self.moving_dirty = true;
            } else {
                self.moving_dirty = true;
            }
        }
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
        if !gravity_scale.is_finite() {
            return;
        }
        if let Some(b) = self.bodies.get_mut(handle) {
            b.gravity_scale = gravity_scale;
        }
    }

    pub fn apply_force(&mut self, handle: BodyHandle, force: Vec3) {
        if !vec3_is_finite(force) {
            return;
        }
        if let Some(b) = self.bodies.get_mut(handle) {
            if b.inv_mass > 0.0 {
                b.external_force += force;
                b.sleeping = false;
                b.sleep_frames = 0;
            }
        }
    }

    pub fn apply_torque(&mut self, handle: BodyHandle, torque: Vec3) {
        if !vec3_is_finite(torque) {
            return;
        }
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
        if !vec3_is_finite(impulse) || !vec3_is_finite(world_point) {
            return;
        }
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
}

impl PhysicsBackend for PhysicsWorld {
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
mod tests;
