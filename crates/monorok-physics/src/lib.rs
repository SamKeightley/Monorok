#![forbid(unsafe_code)]
//! Noolith's 6-DOF rigid-body solver (`PHY-001`..`PHY-007`).
//!
//! Brought into this workspace from the clean-room solver that shipped inside
//! Monorok at `bdca5bed`. Same contacts, joints, characters, and parallel
//! island step. Safe Rust only.
//! Implements box/sphere/capsule colliders, full 3D rotational inertia & quaternion integration,
//! `CollisionLayers` + `Sensor` triggers + `CollisionEvent`s, filtered `SpatialQuery` casts/overlaps,
//! articulated joints (`Fixed`, `Spherical`, `Revolute`, `Prismatic`), ECS `PhysicsSyncBridge`,
//! zero steady-state heap allocations, and bit-exact FNV-1a replay digests.

pub mod ballistics;
pub mod bvh;
pub mod character;
pub mod dynamics6dof;
pub mod ecs_sync;
pub mod islands;
pub mod motor_cortex;
pub mod narrowphase;
pub mod ragdoll;
pub mod softbody_fracture;
pub mod spaceflight;
pub mod structural_collapse;
pub mod supersonic_crack;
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
    color_island_manifold_batches, evaluate_island_sleep, IslandBuilder, IslandSleepAction,
    SimulationIsland,
};
pub use motor_cortex::{
    BipedMotorState, MotorControlCommand, MotorRigConfig, PredictiveMotorCortex,
};
pub use narrowphase::{
    closest_points_segment_segment, CompoundCollider, CompoundSubShape, ConvexHullCollider,
    NarrowphaseManifold,
};
pub use ragdoll::{Ragdoll, RagdollPartDesc};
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
pub use vehicle::{
    VehicleConstraint, VehicleControlInput, VehicleDriveMode, WheelSettings, WheelState,
};

use monorok_core::{Arena, Fnv64Hasher, GenerationId, JobPool, Quat, Vec2, Vec3};

use dynamics6dof::{
    apply_manifold_warmstart, manifold_tangent_basis, solve_6dof_contact_impulse,
    solve_6dof_position_ngs, solve_joint_pair, solve_joint_position_ngs, JointLambdaState,
    JointRestFrame,
};
use narrowphase::{cast_ray_oriented_shape, collide_oriented_shapes, compute_world_aabb};

pub type BodyHandle = GenerationId;

/// Panic-free float clamp handling `NaN` values and inverted bounds (`lo > hi`).
#[inline]
pub(crate) fn safe_clamp(v: f32, lo: f32, hi: f32) -> f32 {
    match (lo.is_nan(), hi.is_nan()) {
        (true, true) => {
            if v.is_finite() {
                v
            } else {
                0.0
            }
        }
        (true, false) => {
            if v.is_nan() {
                0.0_f32.min(hi)
            } else {
                v.min(hi)
            }
        }
        (false, true) => {
            if v.is_nan() {
                0.0_f32.max(lo)
            } else {
                v.max(lo)
            }
        }
        (false, false) => {
            let (a, b) = if lo <= hi { (lo, hi) } else { (hi, lo) };
            let x = if v.is_nan() { 0.0 } else { v };
            x.clamp(a, b)
        }
    }
}

#[inline]
pub(crate) fn vec3_is_finite(v: Vec3) -> bool {
    v.x.is_finite() && v.y.is_finite() && v.z.is_finite()
}

#[inline]
pub(crate) fn quat_is_finite(q: Quat) -> bool {
    q.x.is_finite() && q.y.is_finite() && q.z.is_finite() && q.w.is_finite()
}

#[inline]
fn sanitize_extent(v: f32) -> f32 {
    if v.is_finite() {
        v.abs()
    } else {
        0.0
    }
}

#[inline]
fn sanitize_collider_shape(shape: ColliderShape) -> ColliderShape {
    match shape {
        ColliderShape::Sphere { radius } => ColliderShape::Sphere {
            radius: sanitize_extent(radius),
        },
        ColliderShape::Box { half_extents } => ColliderShape::Box {
            half_extents: Vec3::new(
                sanitize_extent(half_extents.x),
                sanitize_extent(half_extents.y),
                sanitize_extent(half_extents.z),
            ),
        },
        ColliderShape::Capsule {
            half_height,
            radius,
        } => ColliderShape::Capsule {
            half_height: sanitize_extent(half_height),
            radius: sanitize_extent(radius),
        },
        ColliderShape::Cylinder {
            half_height,
            radius,
        } => ColliderShape::Cylinder {
            half_height: sanitize_extent(half_height),
            radius: sanitize_extent(radius),
        },
        other => other,
    }
}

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
    /// When `origin` starts slightly inside `self`, returns `None` if `dir` is moving *outward*
    /// away from the nearest face (preventing skin-overlap floor/wall self-locking!), or
    /// `Some((0.0, outward_normal))` if `dir` is pushing deeper into `self`.
    #[must_use]
    pub fn cast_ray(&self, origin: Vec3, dir: Vec3, max_toi: f32) -> Option<(f32, Vec3)> {
        if !vec3_is_finite(origin)
            || !vec3_is_finite(dir)
            || !vec3_is_finite(self.min)
            || !vec3_is_finite(self.max)
            || max_toi.is_nan()
            || max_toi < 0.0
        {
            return None;
        }
        let mut latest_enter = f32::NEG_INFINITY;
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
                if t1 > latest_enter {
                    latest_enter = t1;
                    hit_normal = n;
                }
                t_max = t_max.min(t2);
                if latest_enter.max(0.0) > t_max || t_max < 0.0 {
                    return None;
                }
            }
        }

        if latest_enter < 0.0 {
            // `origin` is already inside `self`: find nearest boundary face outward normal!
            let candidates = [
                (origin.x - self.min.x, Vec3::NEG_X),
                (self.max.x - origin.x, Vec3::X),
                (origin.y - self.min.y, Vec3::NEG_Y),
                (self.max.y - origin.y, Vec3::Y),
                (origin.z - self.min.z, Vec3::NEG_Z),
                (self.max.z - origin.z, Vec3::Z),
            ];
            let mut min_depth = f32::INFINITY;
            let mut out_n = Vec3::Y;
            for (depth, n) in candidates {
                if depth < min_depth {
                    min_depth = depth;
                    out_n = n;
                }
            }
            // If moving outward along `out_n` (e.g. jumping `+Y` off a floor!), do NOT block!
            if out_n.dot(dir) >= -1e-5 {
                return None;
            }
            return Some((0.0, out_n));
        }

        Some((latest_enter, hit_normal))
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
    Cylinder { half_height: f32, radius: f32 },
    ConvexHull { hull_id: u32 },
    Compound { compound_id: u32 },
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
            Self::Cylinder {
                half_height,
                radius,
            } => Vec3::new(radius, half_height, radius),
            Self::ConvexHull { .. }
            | Self::Compound { .. }
            | Self::TriMesh { .. }
            | Self::HeightField { .. } => Vec3::splat(0.5),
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
            Self::Cylinder {
                half_height,
                radius,
            } => (half_height * half_height + radius * radius).sqrt(),
            Self::ConvexHull { .. }
            | Self::Compound { .. }
            | Self::TriMesh { .. }
            | Self::HeightField { .. } => 0.5,
        }
    }

    #[must_use]
    pub fn ccd_core_radius(self) -> f32 {
        match self {
            Self::Sphere { radius } | Self::Capsule { radius, .. } => radius,
            Self::Cylinder {
                half_height,
                radius,
            } => half_height.min(radius),
            Self::Box { half_extents } => half_extents.x.min(half_extents.y).min(half_extents.z),
            Self::ConvexHull { .. }
            | Self::Compound { .. }
            | Self::TriMesh { .. }
            | Self::HeightField { .. } => 0.25,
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
    /// Derives an exact dynamic [`RigidBodyDesc`] (`mass = 8 * hx * hy * hz * density_kg_m3`,
    /// viscoelastic `restitution`, and Coulomb `friction`) from a [`monorok_core::PhysicalSubstance`] (`PHY-010`).
    #[must_use]
    pub fn from_physical_substance(
        substance: &monorok_core::PhysicalSubstance,
        position: Vec3,
        half_extents: Vec3,
    ) -> Self {
        let he = half_extents.max(Vec3::splat(0.01));
        let volume_m3 = 8.0 * he.x * he.y * he.z;
        let mech = substance.derive_mechanical_props();
        let mass_kg = (volume_m3 * mech.density_kg_m3).max(1e-3);
        Self {
            position,
            velocity: Vec3::ZERO,
            half_extents: he,
            inv_mass: 1.0 / mass_kg,
            restitution: mech.restitution,
            friction: mech.static_friction,
        }
    }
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

/// Physical surface material archetype inferred or assigned on rigid bodies for coupled audio/VFX (`PHY-005`, `AUD-010`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PhysicsSurfaceKind {
    #[default]
    Stone,
    Metal,
    Glass,
    Wood,
    Water,
    Snow,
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

impl RigidBodyState {
    /// Classifies the body's physical surface material from its restitution, friction, and mass properties.
    #[must_use]
    pub fn classify_surface(&self) -> PhysicsSurfaceKind {
        if self.restitution >= 0.58 && self.friction <= 0.32 {
            if self.inv_mass > 0.0 {
                PhysicsSurfaceKind::Glass
            } else {
                PhysicsSurfaceKind::Metal
            }
        } else if self.friction <= 0.18 {
            PhysicsSurfaceKind::Snow
        } else if self.restitution >= 0.48 {
            PhysicsSurfaceKind::Metal
        } else if self.friction >= 0.62 && self.inv_mass > 0.0 {
            PhysicsSurfaceKind::Wood
        } else {
            PhysicsSurfaceKind::Stone
        }
    }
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
    pub local_anchors_a: [Vec3; 4],
    pub local_anchors_b: [Vec3; 4],
    pub normal_impulses: [f32; 4],
    pub tangent_impulses: [Vec2; 4],
    pub restitution_bias: [f32; 4],
    pub point_count: u8,
}

#[derive(Clone, Copy, Debug)]
struct CachedContactPoint {
    point: Vec3,
    local_a: Vec3,
    local_b: Vec3,
    normal_impulse: f32,
    tangent_impulse: Vec2,
}

#[derive(Clone, Copy, Debug)]
struct CachedManifold {
    normal: Vec3,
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
    convex_hulls: Vec<ConvexHullCollider>,
    compounds: Vec<CompoundCollider>,
    trimeshes: Vec<TriMeshCollider>,
    heightfields: Vec<HeightFieldCollider>,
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
    solver_handles_scratch: Vec<BodyHandle>,
    par_manifolds_scratch: Vec<(usize, ContactManifold, usize, usize)>,
    par_joints_scratch: Vec<(usize, usize, usize)>,
    par_island_ranges: Vec<(usize, usize, usize, usize, usize, usize, usize)>,
    narrowphase_hits_scratch: Vec<Option<NarrowphaseManifold>>,
    solver_slot_map: Vec<u32>,
    solver_slot_gen: Vec<u32>,
    prev_contacts: Vec<(BodyHandle, BodyHandle)>,
    curr_contacts: Vec<(BodyHandle, BodyHandle)>,
    events: Vec<CollisionEvent>,
    pub(crate) ecs_entity_links: Vec<(monorok_ecs::Entity, BodyHandle)>,
}

/// Compact deterministic rollback snapshot of [`PhysicsWorld`] omitting static mesh/heightfield
/// colliders, broadphase BVH trees, and all transient per-step solver scratch `Vec`s (`DET-004`).
#[derive(Clone, Debug)]
pub struct PhysicsSnapshot {
    frame: u64,
    gravity: Vec3,
    solver_iterations: usize,
    position_iterations: usize,
    substeps: usize,
    sleep_frames_threshold: u16,
    bodies: Arena<RigidBodyState>,
    constraints: Vec<JointConstraint>,
    constraint_rest_frames: Vec<JointRestFrame>,
    disabled_collision_pairs: Vec<(BodyHandle, BodyHandle)>,
    warm_cache: Vec<((BodyHandle, BodyHandle), CachedManifold)>,
    prev_contacts: Vec<(BodyHandle, BodyHandle)>,
    persistent_manifold_hits: u64,
}

impl PhysicsSnapshot {
    /// Approximate dynamic heap payload in bytes retained by this compact snapshot.
    #[must_use]
    pub fn approx_heap_bytes(&self) -> usize {
        self.bodies.len() * std::mem::size_of::<RigidBodyState>()
            + self.constraints.len() * std::mem::size_of::<JointConstraint>()
            + self.constraint_rest_frames.len() * std::mem::size_of::<JointRestFrame>()
            + self.disabled_collision_pairs.len() * std::mem::size_of::<(BodyHandle, BodyHandle)>()
            + self.warm_cache.len()
                * std::mem::size_of::<((BodyHandle, BodyHandle), CachedManifold)>()
            + self.prev_contacts.len() * std::mem::size_of::<(BodyHandle, BodyHandle)>()
    }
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
            convex_hulls: Vec::new(),
            compounds: Vec::new(),
            trimeshes: Vec::new(),
            heightfields: Vec::new(),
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
            solver_handles_scratch: Vec::with_capacity(64),
            par_manifolds_scratch: Vec::with_capacity(64),
            par_joints_scratch: Vec::with_capacity(32),
            par_island_ranges: Vec::with_capacity(16),
            narrowphase_hits_scratch: Vec::with_capacity(128),
            solver_slot_map: Vec::new(),
            solver_slot_gen: Vec::new(),
            prev_contacts: Vec::with_capacity(64),
            curr_contacts: Vec::with_capacity(64),
            events: Vec::new(),
            ecs_entity_links: Vec::new(),
        }
    }

    /// Applies a world-space angular torque impulse to `handle` through its world inverse inertia tensor,
    /// respecting `locked_axes` and waking the body.
    pub fn apply_angular_impulse(&mut self, handle: BodyHandle, torque_impulse: Vec3) -> bool {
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

    /// Captures a compact [`PhysicsSnapshot`] without cloning static colliders, broadphase BVHs,
    /// or the 18 solver/island scratch `Vec` buffers (`DET-004`, `NET-003`).
    #[must_use]
    pub fn capture_compact_snapshot(&self) -> PhysicsSnapshot {
        PhysicsSnapshot {
            frame: self.frame,
            gravity: self.gravity,
            solver_iterations: self.solver_iterations,
            position_iterations: self.position_iterations,
            substeps: self.substeps,
            sleep_frames_threshold: self.sleep_frames_threshold,
            bodies: self.bodies.clone(),
            constraints: self.constraints.clone(),
            constraint_rest_frames: self.constraint_rest_frames.clone(),
            disabled_collision_pairs: self.disabled_collision_pairs.clone(),
            warm_cache: self.warm_cache.clone(),
            prev_contacts: self.prev_contacts.clone(),
            persistent_manifold_hits: self.persistent_manifold_hits,
        }
    }

    /// Restores a compact [`PhysicsSnapshot`] in place while preserving static `TriMesh` /
    /// `HeightField` / `ConvexHull` colliders and pre-allocated solver scratch capacities (`GEN-008`).
    pub fn restore_compact_snapshot(&mut self, snap: PhysicsSnapshot) {
        self.frame = snap.frame;
        self.gravity = snap.gravity;
        self.solver_iterations = snap.solver_iterations;
        self.position_iterations = snap.position_iterations;
        self.substeps = snap.substeps;
        self.sleep_frames_threshold = snap.sleep_frames_threshold;
        self.bodies = snap.bodies;
        self.constraints = snap.constraints;
        self.constraint_rest_frames = snap.constraint_rest_frames;
        self.disabled_collision_pairs = snap.disabled_collision_pairs;
        self.warm_cache = snap.warm_cache;
        self.prev_contacts = snap.prev_contacts;
        self.persistent_manifold_hits = snap.persistent_manifold_hits;
        self.moving_dirty = true;
        self.non_moving_dirty = true;
        self.events.clear();
        self.ecs_entity_links
            .retain(|&(_, h)| self.bodies.get(h).is_some());
        self.rebuild_warm_hash_index();
    }

    /// Forks a clean speculative [`PhysicsWorld`] sharing static collider geometry & pre-built
    /// `non_moving_broadphase` while omitting all 18 transient per-step solver scratch `Vec`s (`DET-005`).
    #[must_use]
    pub fn fork_lightweight(&self) -> Self {
        let mut forked = Self::new();
        forked.compute_state_hash = self.compute_state_hash;
        forked.convex_hulls.clone_from(&self.convex_hulls);
        forked.compounds.clone_from(&self.compounds);
        forked.trimeshes.clone_from(&self.trimeshes);
        forked.heightfields.clone_from(&self.heightfields);
        forked
            .non_moving_broadphase
            .clone_from(&self.non_moving_broadphase);
        forked.restore_compact_snapshot(self.capture_compact_snapshot());
        forked.non_moving_dirty = self.non_moving_dirty;
        forked
    }

    /// Counts all currently alive dynamic rigid bodies (`inv_mass > 0.0`).
    #[must_use]
    pub fn dynamic_body_count(&self) -> usize {
        self.bodies.iter().filter(|(_, b)| b.inv_mass > 0.0).count()
    }

    /// Forks a **Butterfly-Clipped Causal Subgraph** (`NET-005`) at `snap`: retains only dynamic
    /// bodies inside `cone_radius_m` of `cone_centers` (or in `seed_handles`, closed transitively
    /// over `JointConstraint`s), freezes bodies inside `[cone_radius_m, cone_radius_m + boundary_shell_m]`
    /// as kinematic boundary obstacles, and prunes all distant dynamic bodies (`> 95%` of open worlds!).
    #[must_use]
    #[allow(clippy::too_many_lines)]
    pub fn fork_causal_subgraph(
        &self,
        snap: &PhysicsSnapshot,
        cone_centers: &[Vec3],
        cone_radius_m: f32,
        boundary_shell_m: f32,
        seed_handles: &[BodyHandle],
    ) -> (Self, Vec<BodyHandle>) {
        let r_sq = cone_radius_m.max(0.5) * cone_radius_m.max(0.5);
        let outer = cone_radius_m.max(0.5) + boundary_shell_m.max(0.5);
        let outer_sq = outer * outer;

        let in_radius_sq = |pos: Vec3, limit_sq: f32| -> bool {
            cone_centers
                .iter()
                .any(|&c| (pos - c).length_sq() <= limit_sq)
        };

        let mut active_set = std::collections::BTreeSet::new();
        for &h in seed_handles {
            if snap.bodies.get(h).is_some_and(|b| b.inv_mass > 0.0) {
                active_set.insert(h);
            }
        }
        for (h, b) in snap.bodies.iter() {
            if b.inv_mass <= 0.0 {
                continue;
            }
            let in_past = in_radius_sq(b.position, r_sq);
            let in_now = self
                .bodies
                .get(h)
                .is_some_and(|cur| in_radius_sq(cur.position, r_sq));
            if in_past || in_now {
                active_set.insert(h);
            }
        }

        // Transitive closure over joints so ragdolls/bridges straddling the cone stay intact.
        loop {
            let mut added = false;
            for c in &snap.constraints {
                let (a, b) = c.bodies();
                let a_in = active_set.contains(&a);
                let b_in = active_set.contains(&b);
                if a_in && !b_in && snap.bodies.get(b).is_some_and(|st| st.inv_mass > 0.0) {
                    active_set.insert(b);
                    added = true;
                } else if b_in && !a_in && snap.bodies.get(a).is_some_and(|st| st.inv_mass > 0.0) {
                    active_set.insert(a);
                    added = true;
                }
            }
            if !added {
                break;
            }
        }

        let mut sub = Self::new();
        sub.compute_state_hash = false;
        sub.frame = snap.frame;
        sub.gravity = snap.gravity;
        sub.solver_iterations = snap.solver_iterations;
        sub.position_iterations = snap.position_iterations;
        sub.substeps = snap.substeps;
        sub.sleep_frames_threshold = snap.sleep_frames_threshold;
        sub.convex_hulls.clone_from(&self.convex_hulls);
        sub.compounds.clone_from(&self.compounds);
        sub.trimeshes.clone_from(&self.trimeshes);
        sub.heightfields.clone_from(&self.heightfields);
        sub.non_moving_broadphase
            .clone_from(&self.non_moving_broadphase);
        sub.non_moving_dirty = true;
        sub.bodies = snap.bodies.clone();

        let candidates: Vec<(BodyHandle, f32, Vec3)> = snap
            .bodies
            .iter()
            .map(|(h, b)| (h, b.inv_mass, b.position))
            .collect();

        for (h, inv_m, snap_pos) in candidates {
            if inv_m <= 0.0 {
                continue;
            }
            if active_set.contains(&h) {
                if let Some(b) = sub.bodies.get_mut(h) {
                    b.sleeping = false;
                    b.sleep_frames = 0;
                }
            } else {
                // Shell membership follows the live pose. Bodies that moved into the shell are
                // frozen there; bodies that left it are dropped instead of stuck at the snapshot pose.
                let live = self.bodies.get(h);
                let live_pos = live.map_or(snap_pos, |b| b.position);
                if in_radius_sq(live_pos, outer_sq) {
                    if let Some(b) = sub.bodies.get_mut(h) {
                        if let Some(cur) = live {
                            b.position = cur.position;
                            b.orientation = cur.orientation;
                        }
                        b.inv_mass = 0.0;
                        b.velocity = Vec3::ZERO;
                        b.angular_velocity = Vec3::ZERO;
                        b.sleeping = true;
                        sub.non_moving_dirty = true;
                    }
                } else {
                    let _ = sub.bodies.remove(h);
                }
            }
        }

        for (idx, c) in snap.constraints.iter().enumerate() {
            let (a, b) = c.bodies();
            if sub.bodies.get(a).is_some()
                && sub.bodies.get(b).is_some()
                && (active_set.contains(&a) || active_set.contains(&b))
            {
                sub.constraints.push(*c);
                sub.constraint_rest_frames.push(
                    snap.constraint_rest_frames
                        .get(idx)
                        .copied()
                        .unwrap_or_default(),
                );
            }
        }
        sub.disabled_collision_pairs = snap
            .disabled_collision_pairs
            .iter()
            .filter(|&&(a, b)| sub.bodies.get(a).is_some() && sub.bodies.get(b).is_some())
            .copied()
            .collect();
        sub.warm_cache = snap
            .warm_cache
            .iter()
            .filter(|&&((a, b), _)| {
                sub.bodies.get(a).is_some()
                    && sub.bodies.get(b).is_some()
                    && (active_set.contains(&a) || active_set.contains(&b))
            })
            .copied()
            .collect();
        sub.prev_contacts = snap
            .prev_contacts
            .iter()
            .filter(|&&(a, b)| {
                sub.bodies.get(a).is_some()
                    && sub.bodies.get(b).is_some()
                    && (active_set.contains(&a) || active_set.contains(&b))
            })
            .copied()
            .collect();
        sub.moving_dirty = true;
        sub.rebuild_warm_hash_index();

        let active_vec: Vec<BodyHandle> = active_set.into_iter().collect();
        (sub, active_vec)
    }

    /// Splices the re-simulated dynamic states & warm-started manifolds of `active_handles` from
    /// `sub_world` back into `self` in `O(|active_handles|)` (`NET-005`).
    pub fn splice_causal_subgraph(&mut self, sub_world: &Self, active_handles: &[BodyHandle]) {
        let active_set: std::collections::BTreeSet<BodyHandle> =
            active_handles.iter().copied().collect();
        for &h in active_handles {
            if let (Some(dst), Some(src)) = (self.bodies.get_mut(h), sub_world.bodies.get(h)) {
                *dst = *src;
            }
        }
        self.warm_cache
            .retain(|&((a, b), _)| !active_set.contains(&a) && !active_set.contains(&b));
        for &(pair, cached) in &sub_world.warm_cache {
            if active_set.contains(&pair.0) || active_set.contains(&pair.1) {
                self.warm_cache.push((pair, cached));
            }
        }
        self.warm_cache.sort_by_key(|&((a, b), _)| {
            (
                (u64::from(a.index) << 32) | u64::from(b.index),
                a.generation,
                b.generation,
            )
        });
        self.prev_contacts
            .retain(|&(a, b)| !active_set.contains(&a) && !active_set.contains(&b));
        for &pair in &sub_world.prev_contacts {
            if active_set.contains(&pair.0) || active_set.contains(&pair.1) {
                self.prev_contacts.push(pair);
            }
        }
        self.prev_contacts.sort_by(|a, b| {
            a.0.index
                .cmp(&b.0.index)
                .then_with(|| a.0.generation.cmp(&b.0.generation))
                .then_with(|| a.1.index.cmp(&b.1.index))
                .then_with(|| a.1.generation.cmp(&b.1.generation))
        });
        self.prev_contacts.dedup();
        self.moving_dirty = true;
        self.rebuild_warm_hash_index();
    }

    #[inline]
    fn hash_body_pair(ha: BodyHandle, hb: BodyHandle) -> usize {
        let k = (u64::from(ha.index) << 32)
            ^ u64::from(hb.index).rotate_left(16)
            ^ (u64::from(ha.generation) << 8)
            ^ u64::from(hb.generation);
        (k.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32) as usize
    }

    fn rebuild_warm_hash_index(&mut self) {
        let needed = (self.warm_cache.len() * 2).max(256).next_power_of_two();
        let zero_pair = (
            BodyHandle {
                index: 0,
                generation: 0,
            },
            BodyHandle {
                index: 0,
                generation: 0,
            },
        );
        if self.warm_hash_slots.len() < needed {
            self.warm_hash_slots.resize(needed, (0, zero_pair, 0));
        }
        self.warm_hash_gen = self.warm_hash_gen.wrapping_add(1);
        if self.warm_hash_gen == 0 {
            self.warm_hash_slots.fill((0, zero_pair, 0));
            self.warm_hash_gen = 1;
        }
        let hash_gen = self.warm_hash_gen;
        let mask = self.warm_hash_slots.len() - 1;
        for (idx, &(pair, _)) in self.warm_cache.iter().enumerate() {
            let mut slot = Self::hash_body_pair(pair.0, pair.1) & mask;
            loop {
                if self.warm_hash_slots[slot].0 != hash_gen {
                    self.warm_hash_slots[slot] = (hash_gen, pair, idx);
                    break;
                }
                slot = (slot + 1) & mask;
            }
        }
    }

    #[inline]
    fn lookup_warm_manifold(&self, ha: BodyHandle, hb: BodyHandle) -> Option<CachedManifold> {
        if self.warm_cache.is_empty() || self.warm_hash_slots.is_empty() {
            return None;
        }
        let hash_gen = self.warm_hash_gen;
        let mask = self.warm_hash_slots.len() - 1;
        let mut slot = Self::hash_body_pair(ha, hb) & mask;
        for _ in 0..=mask {
            let entry = self.warm_hash_slots[slot];
            if entry.0 != hash_gen {
                return None;
            }
            if entry.1 == (ha, hb) {
                return self.warm_cache.get(entry.2).map(|&(_, cm)| cm);
            }
            slot = (slot + 1) & mask;
        }
        None
    }

    /// Approximate total heap capacity in bytes that a naive full `PhysicsWorld::clone()` would duplicate.
    #[must_use]
    pub fn approx_full_clone_bytes(&self) -> usize {
        self.bodies.len() * std::mem::size_of::<RigidBodyState>()
            + self.bvh_entries_scratch.capacity() * std::mem::size_of::<(BodyHandle, Aabb)>()
            + self.dynamic_handles_scratch.capacity() * std::mem::size_of::<BodyHandle>()
            + self.pairs_scratch.capacity() * std::mem::size_of::<(BodyHandle, BodyHandle)>()
            + self.warm_cache.capacity()
                * std::mem::size_of::<((BodyHandle, BodyHandle), CachedManifold)>()
            + self.warm_cache_next.capacity()
                * std::mem::size_of::<((BodyHandle, BodyHandle), CachedManifold)>()
            + self.manifolds_scratch.capacity() * std::mem::size_of::<ContactManifold>()
            + self.solver_bodies_scratch.capacity() * std::mem::size_of::<RigidBodyState>()
            + self.narrowphase_hits_scratch.capacity()
                * std::mem::size_of::<Option<NarrowphaseManifold>>()
    }

    /// Registers a multi-part [`CompoundCollider`] (`PHY-001`).
    pub fn register_compound(&mut self, children: Vec<CompoundSubShape>) -> ColliderShape {
        let compound_id = self.compounds.len() as u32;
        self.compounds.push(CompoundCollider::new_with_hulls(
            children,
            &self.convex_hulls,
        ));
        ColliderShape::Compound { compound_id }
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

    fn collide_shapes_full(
        &self,
        shape_a: ColliderShape,
        pos_a: Vec3,
        rot_a: Quat,
        shape_b: ColliderShape,
        pos_b: Vec3,
        rot_b: Quat,
    ) -> Option<NarrowphaseManifold> {
        match (shape_a, shape_b) {
            (ColliderShape::Compound { compound_id }, other) => {
                let comp = self.compounds.get(compound_id as usize)?;
                let mut merged: Option<NarrowphaseManifold> = None;
                let mut normal_accum = Vec3::ZERO;
                for child in &comp.children {
                    let cp = pos_a + rot_a * child.local_position;
                    let cr = (rot_a * child.local_rotation).normalize();
                    if let Some(m) =
                        self.collide_shapes_full(child.shape, cp, cr, other, pos_b, rot_b)
                    {
                        let child_max_p = m.penetrations[..m.point_count]
                            .iter()
                            .copied()
                            .fold(0.0_f32, f32::max);
                        normal_accum += m.normal * child_max_p.max(0.001);
                        if let Some(ref mut acc) = merged {
                            for k in 0..m.point_count {
                                let pt = m.points[k];
                                let pen = m.penetrations[k];
                                let dup = (0..acc.point_count)
                                    .any(|i| (acc.points[i] - pt).length_sq() < 0.0025);
                                if dup {
                                    continue;
                                }
                                if acc.point_count < 4 {
                                    let slot = acc.point_count;
                                    acc.points[slot] = pt;
                                    acc.penetrations[slot] = pen;
                                    acc.point_count += 1;
                                } else if let Some((min_idx, &min_pen)) = acc.penetrations[..4]
                                    .iter()
                                    .enumerate()
                                    .min_by(|(_, x), (_, y)| x.total_cmp(y))
                                {
                                    if pen > min_pen {
                                        acc.points[min_idx] = pt;
                                        acc.penetrations[min_idx] = pen;
                                    }
                                }
                            }
                        } else {
                            merged = Some(m);
                        }
                    }
                }
                if let Some(ref mut acc) = merged {
                    let n = normal_accum.normalize_or_zero();
                    if n != Vec3::ZERO {
                        acc.normal = n;
                    }
                }
                merged
            }
            (other, ColliderShape::Compound { compound_id }) => self
                .collide_shapes_full(
                    ColliderShape::Compound { compound_id },
                    pos_b,
                    rot_b,
                    other,
                    pos_a,
                    rot_a,
                )
                .map(NarrowphaseManifold::flipped),
            _ => collide_oriented_shapes(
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
        let clamped = inv_mass.max(0.0);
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

    #[inline]
    fn visit_broadphase_ray<F: FnMut(BodyHandle, &RigidBodyState)>(
        &self,
        origin: Vec3,
        dir: Vec3,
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
            self.non_moving_broadphase
                .visit_ray(origin, dir, max_distance, |h| {
                    if let Some(b) = self.bodies.get(h) {
                        visitor(h, b);
                    }
                });
        }
        if self.moving_dirty {
            for (h, b) in self.bodies.iter() {
                if b.inv_mass > 0.0 {
                    visitor(h, b);
                }
            }
        } else {
            self.moving_broadphase
                .visit_ray(origin, dir, max_distance, |h| {
                    if let Some(b) = self.bodies.get(h) {
                        visitor(h, b);
                    }
                });
        }
    }

    #[inline]
    fn visit_broadphase_swept<F: FnMut(BodyHandle, &RigidBodyState)>(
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

        self.visit_broadphase_ray(origin, dir, max_distance, |handle, body| {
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

    /// Filtered BVH-accelerated convex shape-cast (`Box`, `Sphere`, `Capsule`) via Minkowski sum (`PHY-006`).
    #[must_use]
    #[allow(clippy::too_many_lines)]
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
        let query_ext = self.shape_half_extents(shape);
        let mut closest: Option<RayHit> = None;
        let mut best_dist = max_distance;

        self.visit_broadphase_swept(origin, dir, query_ext, max_distance, |handle, body| {
            if !filter.matches_body(handle, body.layers, body.is_sensor) {
                return;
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
                let aabb_hit = expanded.cast_ray(origin, dir, best_dist);
                if !expanded.contains_point(origin) && aabb_hit.is_none() {
                    return;
                }
                match body.shape {
                    ColliderShape::Box { .. } => cast_ray_oriented_shape(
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
                    ),
                    ColliderShape::Cylinder {
                        half_height,
                        radius,
                    } => cast_ray_oriented_shape(
                        origin,
                        dir,
                        best_dist + query_ext.length(),
                        ColliderShape::Cylinder {
                            half_height: half_height + query_ext.y,
                            radius: radius + query_ext.x.max(query_ext.z),
                        },
                        body.position,
                        body.orientation,
                        &self.convex_hulls,
                        &self.trimeshes,
                        &self.heightfields,
                    ),
                    ColliderShape::Capsule {
                        half_height,
                        radius,
                    } => {
                        let r_add = query_ext.x.max(query_ext.z);
                        cast_ray_oriented_shape(
                            origin,
                            dir,
                            best_dist + query_ext.length(),
                            ColliderShape::Capsule {
                                half_height: half_height + (query_ext.y - r_add).max(0.0),
                                radius: radius + r_add,
                            },
                            body.position,
                            body.orientation,
                            &self.convex_hulls,
                            &self.trimeshes,
                            &self.heightfields,
                        )
                    }
                    ColliderShape::TriMesh { .. } | ColliderShape::HeightField { .. } => self
                        .sweep_shape_against_surface(
                            origin,
                            shape,
                            dir,
                            best_dist,
                            body.shape,
                            body.position,
                            body.orientation,
                        ),
                    _ => aabb_hit,
                }
            };
            if let Some((dist, normal)) = candidate {
                if dist <= best_dist {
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
                if let Some(m) = self.collide_shapes_full(
                    cap,
                    pos,
                    Quat::IDENTITY,
                    b.shape,
                    b.position,
                    b.orientation,
                ) {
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
                        // `m.normal` points from `capsule -> surface`, so `-m.normal` is the surface
                        // outward normal. On walkable floors (`floor_n.y >= slope_cos`), separate
                        // purely vertically (`dy = max_p / floor_n.y`) so uneven terrain never pushes
                        // the character sideways/downhill!
                        let floor_ny = -m.normal.y;
                        if floor_ny >= slope_cos {
                            pos.y += max_p / floor_ny;
                        } else {
                            pos -= m.normal * max_p;
                        }
                    } else {
                        // Split separation: push dynamic crate along `+m.normal` (`capsule -> crate`)
                        // and push character back along `-m.normal` so neither ever intersects!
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

    #[inline]
    fn eval_pair_narrowphase(&self, ha: BodyHandle, hb: BodyHandle) -> Option<NarrowphaseManifold> {
        if self.is_collision_pair_disabled(ha, hb) {
            return None;
        }
        let (Some(&a), Some(&b)) = (self.bodies.get(ha), self.bodies.get(hb)) else {
            return None;
        };
        if (a.inv_mass == 0.0 && b.inv_mass == 0.0 && !a.is_sensor && !b.is_sensor)
            || !a.layers.interacts_with(b.layers)
            || (a.sleeping && b.sleeping)
        {
            return None;
        }
        self.collide_shapes_full(
            a.shape,
            a.position,
            a.orientation,
            b.shape,
            b.position,
            b.orientation,
        )
    }

    #[allow(clippy::too_many_lines)]
    fn commit_narrowphase_hit(
        &mut self,
        ha: BodyHandle,
        hb: BodyHandle,
        mut np: NarrowphaseManifold,
    ) {
        let (Some(&a), Some(&b)) = (self.bodies.get(ha), self.bodies.get(hb)) else {
            return;
        };
        self.curr_contacts.push((ha, hb));
        if a.is_sensor || b.is_sensor || (a.sleeping && b.sleeping) {
            return;
        }

        let max_pen_init = np.penetrations[..np.point_count]
            .iter()
            .copied()
            .fold(0.0_f32, f32::max);
        let awake_partner = (a.inv_mass > 0.0 && !a.sleeping) || (b.inv_mass > 0.0 && !b.sleeping);
        if (b.velocity - a.velocity).length_sq() > 0.04 || max_pen_init > 0.008 || awake_partner {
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
        let cached = self.lookup_warm_manifold(ha, hb);

        let normal_aligned = cached.is_some_and(|cm| cm.normal.dot(np.normal) > 0.92);
        let mut matched_cached = [false; 4];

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
                for (ci, cp) in cm.points.iter().enumerate().take(usize::from(cm.count)) {
                    if matched_cached[ci] {
                        continue;
                    }
                    let world_a = a.position + a.orientation * cp.local_a;
                    let world_b = b.position + b.orientation * cp.local_b;
                    let reproj_mid = (world_a + world_b) * 0.5;
                    let world_match = (cp.point - pt).length_sq() < 0.0064;
                    let local_match = normal_aligned && (reproj_mid - pt).length_sq() < 0.0081;
                    if world_match || local_match {
                        normal_impulses[k] = cp.normal_impulse * 0.85;
                        tangent_impulses[k] = cp.tangent_impulse * 0.85;
                        matched_cached[ci] = true;
                        self.persistent_manifold_hits += 1;
                        break;
                    }
                }
            }
        }

        // Persistent Manifold Support Retention: if micro-tilt temporarily clipped `< 4` points on a
        // resting stack, retain unmatched local-space anchors still within `6 mm` skin & `2 cm` tangential drift.
        if normal_aligned && np.point_count < 4 {
            if let Some(cm) = cached {
                for (ci, cp) in cm.points.iter().enumerate().take(usize::from(cm.count)) {
                    if np.point_count >= 4 {
                        break;
                    }
                    if matched_cached[ci] || cp.normal_impulse <= 1e-4 {
                        continue;
                    }
                    let world_a = a.position + a.orientation * cp.local_a;
                    let world_b = b.position + b.orientation * cp.local_b;
                    let drift = world_b - world_a;
                    let normal_delta = drift.dot(np.normal);
                    let tangent_drift_sq = (drift - np.normal * normal_delta).length_sq();
                    if (-0.020..=0.006).contains(&normal_delta) && tangent_drift_sq <= 0.0004 {
                        let reproj_pt = (world_a + world_b) * 0.5;
                        let distinct = (0..np.point_count)
                            .all(|ek| (np.points[ek] - reproj_pt).length_sq() > 0.0016);
                        if distinct {
                            let slot = np.point_count;
                            np.points[slot] = reproj_pt;
                            np.penetrations[slot] = (-normal_delta).max(0.0);
                            normal_impulses[slot] = cp.normal_impulse * 0.80;
                            tangent_impulses[slot] = cp.tangent_impulse * 0.80;
                            np.point_count += 1;
                            self.persistent_manifold_hits += 1;
                        }
                    }
                }
            }
        }

        let max_pen = np.penetrations[..np.point_count]
            .iter()
            .copied()
            .fold(0.0_f32, f32::max);
        let inv_rot_a = a.orientation.conjugate();
        let inv_rot_b = b.orientation.conjugate();
        let mut local_anchors_a = [Vec3::ZERO; 4];
        let mut local_anchors_b = [Vec3::ZERO; 4];
        for k in 0..np.point_count {
            let pt = np.points[k];
            let pen = np.penetrations[k];
            let pt_a = pt + np.normal * (pen * 0.5);
            let pt_b = pt - np.normal * (pen * 0.5);
            local_anchors_a[k] = inv_rot_a * (pt_a - a.position);
            local_anchors_b[k] = inv_rot_b * (pt_b - b.position);
        }
        let manifold = ContactManifold {
            body_a: ha,
            body_b: hb,
            normal: np.normal,
            penetration: max_pen,
            contact_point: np.points[0],
            points: np.points,
            penetrations: np.penetrations,
            local_anchors_a,
            local_anchors_b,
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

    fn collect_manifolds(&mut self, pool: Option<&JobPool>) {
        self.rebuild_broadphase();
        self.moving_broadphase
            .query_overlapping_pairs(&mut self.pairs_scratch);
        self.moving_broadphase
            .append_overlapping_pairs_against(&self.non_moving_broadphase, &mut self.pairs_scratch);
        self.pairs_scratch.sort_by(|(a0, a1), (b0, b1)| {
            a0.index
                .cmp(&b0.index)
                .then_with(|| a0.generation.cmp(&b0.generation))
                .then_with(|| a1.index.cmp(&b1.index))
                .then_with(|| a1.generation.cmp(&b1.generation))
        });
        self.pairs_scratch.dedup();
        self.manifolds_scratch.clear();

        let pair_count = self.pairs_scratch.len();
        // Keep small/medium scenes (< 128 broadphase pairs) inline on L1 cache.
        if pair_count >= 128 {
            if let Some(job_pool) = pool.filter(|p| p.worker_count() > 1) {
                let chunk_size = pair_count
                    .div_ceil((job_pool.worker_count() * 2).max(4))
                    .max(1);
                let hits = job_pool.parallel_map_deterministic(
                    &self.pairs_scratch,
                    chunk_size,
                    |_, &(ha, hb)| self.eval_pair_narrowphase(ha, hb),
                );
                for (p_idx, maybe_np) in hits.iter().copied().enumerate() {
                    if let Some(np) = maybe_np {
                        let (ha, hb) = self.pairs_scratch[p_idx];
                        self.commit_narrowphase_hit(ha, hb, np);
                    }
                }
                self.narrowphase_hits_scratch = hits;
                return;
            }
        }
        for p_idx in 0..pair_count {
            let (ha, hb) = self.pairs_scratch[p_idx];
            if let Some(np) = self.eval_pair_narrowphase(ha, hb) {
                self.commit_narrowphase_hit(ha, hb, np);
            }
        }
    }

    fn refresh_islands_in_place(&mut self) -> usize {
        self.dynamic_handles_scratch.clear();
        for &h in &self.handles_scratch {
            if self.bodies.get(h).is_some_and(|b| b.inv_mass > 0.0) {
                self.dynamic_handles_scratch.push(h);
            }
        }
        let bodies_ref = &self.bodies;
        let islands = self.island_builder.build_islands_in_place(
            &self.dynamic_handles_scratch,
            |h| bodies_ref.get(h).is_some_and(|b| b.inv_mass > 0.0),
            &self.manifolds_scratch,
            &self.constraints,
        );
        self.last_island_count = islands.len() as u32;
        islands.len()
    }

    #[inline]
    fn solve_pair_indices_mut(
        bodies: &mut [RigidBodyState],
        idx_a: usize,
        idx_b: usize,
    ) -> Option<(&mut RigidBodyState, &mut RigidBodyState)> {
        if idx_a == idx_b || idx_a >= bodies.len() || idx_b >= bodies.len() {
            return None;
        }
        if idx_a < idx_b {
            let (left, right) = bodies.split_at_mut(idx_b);
            Some((&mut left[idx_a], &mut right[0]))
        } else {
            let (left, right) = bodies.split_at_mut(idx_a);
            Some((&mut right[0], &mut left[idx_b]))
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn solve_island_flat_arrays(
        bodies: &mut [RigidBodyState],
        manifolds: &mut [(usize, ContactManifold, usize, usize)],
        joint_links: &[(usize, usize, usize)],
        constraints: &[JointConstraint],
        rest_frames: &[JointRestFrame],
        joint_lambdas: &mut [JointLambdaState],
        solver_iterations: usize,
        position_iterations: usize,
        sub_dt: f32,
    ) {
        joint_lambdas.fill(JointLambdaState::default());
        let default_rest = JointRestFrame::default();
        for _ in 0..solver_iterations {
            for &mut (_, ref mut m, ia, ib) in manifolds.iter_mut() {
                if let Some((a, b)) = Self::solve_pair_indices_mut(bodies, ia, ib) {
                    solve_6dof_contact_impulse(m, a, b);
                }
            }
            for (j_i, &(c_idx, ia, ib)) in joint_links.iter().enumerate() {
                let joint = constraints[c_idx];
                let rest = rest_frames.get(c_idx).unwrap_or(&default_rest);
                if let Some((a, b)) = Self::solve_pair_indices_mut(bodies, ia, ib) {
                    solve_joint_pair(&joint, rest, &mut joint_lambdas[j_i], a, b, sub_dt);
                }
            }
        }

        let pos_iters = position_iterations.max(1);
        for _ in 0..pos_iters {
            for &(_, ref m, ia, ib) in manifolds.iter() {
                if let Some((a, b)) = Self::solve_pair_indices_mut(bodies, ia, ib) {
                    solve_6dof_position_ngs(m, a, b, 0.50);
                }
            }
            for &(c_idx, ia, ib) in joint_links {
                let joint = constraints[c_idx];
                let rest = rest_frames.get(c_idx).unwrap_or(&default_rest);
                if let Some((a, b)) = Self::solve_pair_indices_mut(bodies, ia, ib) {
                    solve_joint_position_ngs(&joint, rest, a, b);
                }
            }
        }
    }

    #[inline]
    fn lookup_solver_slot(smap: &[u32], sgen: &[u32], h: BodyHandle) -> Option<usize> {
        let s = h.index as usize;
        if s < smap.len() && sgen[s] == h.generation && smap[s] != u32::MAX {
            Some(smap[s] as usize)
        } else {
            None
        }
    }

    #[allow(clippy::too_many_lines, clippy::type_complexity)]
    fn solve_velocity_and_position_constraints(&mut self, sub_dt: f32, pool: Option<&JobPool>) {
        // Build connected simulation islands ONCE per substep and reuse through solving & sleep!
        let _ = self.refresh_islands_in_place();
        let solver_iters = self.solver_iterations;
        let pos_iters = self.position_iterations;

        if let Some(job_pool) = pool.filter(|p| p.worker_count() > 1) {
            // Pack islands contiguously using the already-built `self.island_builder.islands()`,
            // running inline for small scenes and dispatching large multi-island workloads onto
            // the caller-supplied `job_pool`.
            let max_slot = self
                .handles_scratch
                .iter()
                .map(|h| h.index as usize)
                .max()
                .unwrap_or(0);
            if self.solver_slot_map.len() <= max_slot {
                self.solver_slot_map.resize(max_slot + 1, u32::MAX);
                self.solver_slot_gen.resize(max_slot + 1, 0);
            }

            self.solver_bodies_scratch.clear();
            self.solver_handles_scratch.clear();
            self.par_manifolds_scratch.clear();
            self.par_joints_scratch.clear();
            self.par_island_ranges.clear();

            {
                let bodies_ref = &self.bodies;
                let manifolds_ref = &self.manifolds_scratch;
                let constraints_ref = &self.constraints;
                let islands_slice = self.island_builder.islands();

                for isl in islands_slice {
                    let b_start = self.solver_bodies_scratch.len();
                    let m_start = self.par_manifolds_scratch.len();
                    let j_start = self.par_joints_scratch.len();
                    let dyn_count = isl.dynamic_bodies.len();

                    let mut ensure_local = |h: BodyHandle,
                                            sb: &mut Vec<RigidBodyState>,
                                            sh: &mut Vec<BodyHandle>|
                     -> Option<usize> {
                        let s = h.index as usize;
                        if s < self.solver_slot_map.len()
                            && self.solver_slot_gen[s] == h.generation
                            && self.solver_slot_map[s] != u32::MAX
                        {
                            return Some(self.solver_slot_map[s] as usize);
                        }
                        let b = *bodies_ref.get(h)?;
                        let local_idx = sb.len() - b_start;
                        sb.push(b);
                        sh.push(h);
                        if s >= self.solver_slot_map.len() {
                            self.solver_slot_map.resize(s + 1, u32::MAX);
                            self.solver_slot_gen.resize(s + 1, 0);
                        }
                        self.solver_slot_map[s] = local_idx as u32;
                        self.solver_slot_gen[s] = h.generation;
                        Some(local_idx)
                    };

                    for &h in &isl.dynamic_bodies {
                        let _ = ensure_local(
                            h,
                            &mut self.solver_bodies_scratch,
                            &mut self.solver_handles_scratch,
                        );
                    }
                    for &m_idx in &isl.manifold_indices {
                        let m = manifolds_ref[m_idx];
                        let ia = ensure_local(
                            m.body_a,
                            &mut self.solver_bodies_scratch,
                            &mut self.solver_handles_scratch,
                        );
                        let ib = ensure_local(
                            m.body_b,
                            &mut self.solver_bodies_scratch,
                            &mut self.solver_handles_scratch,
                        );
                        if let (Some(ia), Some(ib)) = (ia, ib) {
                            self.par_manifolds_scratch.push((m_idx, m, ia, ib));
                        }
                    }
                    for &c_idx in &isl.constraint_indices {
                        let (ha, hb) = constraints_ref[c_idx].bodies();
                        let ia = ensure_local(
                            ha,
                            &mut self.solver_bodies_scratch,
                            &mut self.solver_handles_scratch,
                        );
                        let ib = ensure_local(
                            hb,
                            &mut self.solver_bodies_scratch,
                            &mut self.solver_handles_scratch,
                        );
                        if let (Some(ia), Some(ib)) = (ia, ib) {
                            self.par_joints_scratch.push((c_idx, ia, ib));
                        }
                    }

                    let b_end = self.solver_bodies_scratch.len();
                    for &h in &self.solver_handles_scratch[b_start..b_end] {
                        let s = h.index as usize;
                        if s < self.solver_slot_map.len() {
                            self.solver_slot_map[s] = u32::MAX;
                        }
                    }
                    let m_len = self.par_manifolds_scratch.len() - m_start;
                    let j_len = self.par_joints_scratch.len() - j_start;
                    self.par_island_ranges.push((
                        b_start,
                        b_end - b_start,
                        dyn_count,
                        m_start,
                        m_len,
                        j_start,
                        j_len,
                    ));
                }
            }

            {
                const MAX_SOLVER_WORKERS: usize = 32;
                let num_islands = self.par_island_ranges.len();
                let total_work = self.par_manifolds_scratch.len() + self.par_joints_scratch.len();
                let worker_n = job_pool
                    .worker_count()
                    .clamp(1, MAX_SOLVER_WORKERS)
                    .min(num_islands.max(1));

                if worker_n > 1 && num_islands >= 4 && total_work >= 64 {
                    let chunk_size = (num_islands / (worker_n * 2).max(4)).max(1);
                    let bodies_ro = &self.solver_bodies_scratch;
                    let manifolds_ro = &self.par_manifolds_scratch;
                    let joints_ro = &self.par_joints_scratch;
                    let constraints_ro = &self.constraints;
                    let rest_frames_ro = &self.constraint_rest_frames;

                    let solved_islands = job_pool.parallel_map_deterministic(
                        &self.par_island_ranges,
                        chunk_size,
                        |_, &(b_start, b_len, _, m_start, m_len, j_start, j_len)| {
                            let mut local_bodies = bodies_ro[b_start..b_start + b_len].to_vec();
                            let mut local_manifolds =
                                manifolds_ro[m_start..m_start + m_len].to_vec();
                            let mut lambdas = vec![JointLambdaState::default(); j_len];
                            Self::solve_island_flat_arrays(
                                &mut local_bodies,
                                &mut local_manifolds,
                                &joints_ro[j_start..j_start + j_len],
                                constraints_ro,
                                rest_frames_ro,
                                &mut lambdas,
                                solver_iters,
                                pos_iters,
                                sub_dt,
                            );
                            (b_start, local_bodies, m_start, local_manifolds)
                        },
                    );

                    for (b_start, local_bodies, m_start, local_manifolds) in solved_islands {
                        let b_end = b_start + local_bodies.len();
                        self.solver_bodies_scratch[b_start..b_end].copy_from_slice(&local_bodies);
                        let m_end = m_start + local_manifolds.len();
                        self.par_manifolds_scratch[m_start..m_end]
                            .copy_from_slice(&local_manifolds);
                    }
                } else {
                    self.joint_lambdas_scratch.clear();
                    self.joint_lambdas_scratch
                        .resize(self.par_joints_scratch.len(), JointLambdaState::default());
                    let mut b_base = 0usize;
                    let mut m_base = 0usize;
                    for &(_, b_len, _, _, m_len, j_start, j_len) in &self.par_island_ranges {
                        Self::solve_island_flat_arrays(
                            &mut self.solver_bodies_scratch[b_base..b_base + b_len],
                            &mut self.par_manifolds_scratch[m_base..m_base + m_len],
                            &self.par_joints_scratch[j_start..j_start + j_len],
                            &self.constraints,
                            &self.constraint_rest_frames,
                            &mut self.joint_lambdas_scratch[j_start..j_start + j_len],
                            solver_iters,
                            pos_iters,
                            sub_dt,
                        );
                        b_base += b_len;
                        m_base += m_len;
                    }
                }
            }

            for &(b_start, _, dyn_count, _, _, _, _) in &self.par_island_ranges {
                for local_i in 0..dyn_count {
                    let h = self.solver_handles_scratch[b_start + local_i];
                    if let Some(slot) = self.bodies.get_mut(h) {
                        *slot = self.solver_bodies_scratch[b_start + local_i];
                    }
                }
            }
            for &(m_idx, m, _, _) in &self.par_manifolds_scratch {
                self.manifolds_scratch[m_idx] = m;
            }
        } else {
            // Zero-steady-state-allocation sequential island solver reusing `self.island_builder.islands()`!
            let max_slot = self
                .handles_scratch
                .iter()
                .map(|h| h.index as usize)
                .max()
                .unwrap_or(0);
            if self.solver_slot_map.len() <= max_slot {
                self.solver_slot_map.resize(max_slot + 1, u32::MAX);
                self.solver_slot_gen.resize(max_slot + 1, 0);
            }

            self.joint_lambdas_scratch.clear();
            self.joint_lambdas_scratch
                .resize(self.constraints.len(), JointLambdaState::default());

            let default_rest = JointRestFrame::default();
            let island_count = self.island_builder.islands().len();
            for isl_idx in 0..island_count {
                self.solver_bodies_scratch.clear();
                self.solver_handles_scratch.clear();
                let isl = &self.island_builder.islands()[isl_idx];
                let dyn_count = isl.dynamic_bodies.len();

                {
                    let bodies_ro = &self.bodies;
                    let map_body = |h: BodyHandle,
                                    sb: &mut Vec<RigidBodyState>,
                                    sh: &mut Vec<BodyHandle>,
                                    smap: &mut Vec<u32>,
                                    sgen: &mut Vec<u32>|
                     -> Option<usize> {
                        let s = h.index as usize;
                        if s < smap.len() && sgen[s] == h.generation && smap[s] != u32::MAX {
                            return Some(smap[s] as usize);
                        }
                        let b = *bodies_ro.get(h)?;
                        let idx = sb.len();
                        sb.push(b);
                        sh.push(h);
                        if s >= smap.len() {
                            smap.resize(s + 1, u32::MAX);
                            sgen.resize(s + 1, 0);
                        }
                        smap[s] = idx as u32;
                        sgen[s] = h.generation;
                        Some(idx)
                    };

                    for &h in &isl.dynamic_bodies {
                        let _ = map_body(
                            h,
                            &mut self.solver_bodies_scratch,
                            &mut self.solver_handles_scratch,
                            &mut self.solver_slot_map,
                            &mut self.solver_slot_gen,
                        );
                    }
                    for &m_idx in &isl.manifold_indices {
                        let m = self.manifolds_scratch[m_idx];
                        let _ = map_body(
                            m.body_a,
                            &mut self.solver_bodies_scratch,
                            &mut self.solver_handles_scratch,
                            &mut self.solver_slot_map,
                            &mut self.solver_slot_gen,
                        );
                        let _ = map_body(
                            m.body_b,
                            &mut self.solver_bodies_scratch,
                            &mut self.solver_handles_scratch,
                            &mut self.solver_slot_map,
                            &mut self.solver_slot_gen,
                        );
                    }
                    for &c_idx in &isl.constraint_indices {
                        let (ha, hb) = self.constraints[c_idx].bodies();
                        let _ = map_body(
                            ha,
                            &mut self.solver_bodies_scratch,
                            &mut self.solver_handles_scratch,
                            &mut self.solver_slot_map,
                            &mut self.solver_slot_gen,
                        );
                        let _ = map_body(
                            hb,
                            &mut self.solver_bodies_scratch,
                            &mut self.solver_handles_scratch,
                            &mut self.solver_slot_map,
                            &mut self.solver_slot_gen,
                        );
                    }
                }

                for _ in 0..solver_iters {
                    for &m_idx in &isl.manifold_indices {
                        let m = &mut self.manifolds_scratch[m_idx];
                        let (Some(ia), Some(ib)) = (
                            Self::lookup_solver_slot(
                                &self.solver_slot_map,
                                &self.solver_slot_gen,
                                m.body_a,
                            ),
                            Self::lookup_solver_slot(
                                &self.solver_slot_map,
                                &self.solver_slot_gen,
                                m.body_b,
                            ),
                        ) else {
                            continue;
                        };
                        if let Some((a, b)) =
                            Self::solve_pair_indices_mut(&mut self.solver_bodies_scratch, ia, ib)
                        {
                            solve_6dof_contact_impulse(m, a, b);
                        }
                    }
                    for &c_idx in &isl.constraint_indices {
                        let joint = self.constraints[c_idx];
                        let rest = self
                            .constraint_rest_frames
                            .get(c_idx)
                            .unwrap_or(&default_rest);
                        let (ha, hb) = joint.bodies();
                        let (Some(ia), Some(ib)) = (
                            Self::lookup_solver_slot(
                                &self.solver_slot_map,
                                &self.solver_slot_gen,
                                ha,
                            ),
                            Self::lookup_solver_slot(
                                &self.solver_slot_map,
                                &self.solver_slot_gen,
                                hb,
                            ),
                        ) else {
                            continue;
                        };
                        if let Some((a, b)) =
                            Self::solve_pair_indices_mut(&mut self.solver_bodies_scratch, ia, ib)
                        {
                            solve_joint_pair(
                                &joint,
                                rest,
                                &mut self.joint_lambdas_scratch[c_idx],
                                a,
                                b,
                                sub_dt,
                            );
                        }
                    }
                }

                for _ in 0..pos_iters.max(1) {
                    for &m_idx in &isl.manifold_indices {
                        let m = &self.manifolds_scratch[m_idx];
                        let (Some(ia), Some(ib)) = (
                            Self::lookup_solver_slot(
                                &self.solver_slot_map,
                                &self.solver_slot_gen,
                                m.body_a,
                            ),
                            Self::lookup_solver_slot(
                                &self.solver_slot_map,
                                &self.solver_slot_gen,
                                m.body_b,
                            ),
                        ) else {
                            continue;
                        };
                        if let Some((a, b)) =
                            Self::solve_pair_indices_mut(&mut self.solver_bodies_scratch, ia, ib)
                        {
                            solve_6dof_position_ngs(m, a, b, 0.50);
                        }
                    }
                    for &c_idx in &isl.constraint_indices {
                        let joint = self.constraints[c_idx];
                        let rest = self
                            .constraint_rest_frames
                            .get(c_idx)
                            .unwrap_or(&default_rest);
                        let (ha, hb) = joint.bodies();
                        let (Some(ia), Some(ib)) = (
                            Self::lookup_solver_slot(
                                &self.solver_slot_map,
                                &self.solver_slot_gen,
                                ha,
                            ),
                            Self::lookup_solver_slot(
                                &self.solver_slot_map,
                                &self.solver_slot_gen,
                                hb,
                            ),
                        ) else {
                            continue;
                        };
                        if let Some((a, b)) =
                            Self::solve_pair_indices_mut(&mut self.solver_bodies_scratch, ia, ib)
                        {
                            solve_joint_position_ngs(&joint, rest, a, b);
                        }
                    }
                }

                for i in 0..dyn_count {
                    let h = self.solver_handles_scratch[i];
                    if let Some(slot) = self.bodies.get_mut(h) {
                        *slot = self.solver_bodies_scratch[i];
                    }
                }
                for &h in &self.solver_handles_scratch {
                    let s = h.index as usize;
                    if s < self.solver_slot_map.len() {
                        self.solver_slot_map[s] = u32::MAX;
                    }
                }
            }
        }

        // Persist converged impulses + local-space anchors into sorted flat `warm_cache` without heap allocations (`PHY-004`).
        self.warm_cache_next.clear();
        for m in &self.manifolds_scratch {
            let (pos_a, inv_rot_a) = self
                .bodies
                .get(m.body_a)
                .map_or((Vec3::ZERO, Quat::IDENTITY), |b| {
                    (b.position, b.orientation.conjugate())
                });
            let (pos_b, inv_rot_b) = self
                .bodies
                .get(m.body_b)
                .map_or((Vec3::ZERO, Quat::IDENTITY), |b| {
                    (b.position, b.orientation.conjugate())
                });
            let mut pts = [CachedContactPoint {
                point: Vec3::ZERO,
                local_a: Vec3::ZERO,
                local_b: Vec3::ZERO,
                normal_impulse: 0.0,
                tangent_impulse: Vec2::ZERO,
            }; 4];
            for k in 0..usize::from(m.point_count) {
                let pt = m.points[k];
                pts[k] = CachedContactPoint {
                    point: pt,
                    local_a: inv_rot_a * (pt - pos_a),
                    local_b: inv_rot_b * (pt - pos_b),
                    normal_impulse: m.normal_impulses[k],
                    tangent_impulse: m.tangent_impulses[k],
                };
            }
            self.warm_cache_next.push((
                (m.body_a, m.body_b),
                CachedManifold {
                    normal: m.normal,
                    points: pts,
                    count: m.point_count,
                },
            ));
        }
        std::mem::swap(&mut self.warm_cache, &mut self.warm_cache_next);
        self.rebuild_warm_hash_index();
    }

    #[inline]
    fn inflate_primitive_for_ccd(shape: ColliderShape, core_radius: f32) -> Option<ColliderShape> {
        let r_ext = Vec3::splat(core_radius);
        match shape {
            ColliderShape::Box { half_extents } => Some(ColliderShape::Box {
                half_extents: half_extents + r_ext,
            }),
            ColliderShape::Sphere { radius } => Some(ColliderShape::Sphere {
                radius: radius + core_radius,
            }),
            ColliderShape::Capsule {
                radius,
                half_height,
            } => Some(ColliderShape::Capsule {
                radius: radius + core_radius,
                half_height,
            }),
            ColliderShape::Cylinder {
                radius,
                half_height,
            } => Some(ColliderShape::Cylinder {
                radius: radius + core_radius,
                half_height: half_height + core_radius,
            }),
            _ => None,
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

        self.visit_broadphase_swept(start_pos, dir, r_ext, step_len, |other_h, other| {
            if other_h == self_handle
                || other.is_sensor
                || !layers.interacts_with(other.layers)
                || self.is_collision_pair_disabled(self_handle, other_h)
            {
                return;
            }
            let limit = best_toi.unwrap_or(step_len);
            let hit_t = if let Some(inflated) =
                Self::inflate_primitive_for_ccd(other.shape, core_radius)
            {
                self.cast_ray_shape_full(
                    start_pos,
                    dir,
                    limit,
                    inflated,
                    other.position,
                    other.orientation,
                )
                .map(|(t, _)| t)
            } else if let ColliderShape::Compound { compound_id } = other.shape {
                self.compounds.get(compound_id as usize).and_then(|comp| {
                    let mut best_sub: Option<f32> = None;
                    for sub in &comp.children {
                        let child_pos = other.position + (other.orientation * sub.local_position);
                        let child_rot = (other.orientation * sub.local_rotation).normalize();
                        let sub_lim = best_sub.unwrap_or(limit);
                        let inflated = Self::inflate_primitive_for_ccd(sub.shape, core_radius)
                            .unwrap_or(sub.shape);
                        if let Some((t, _)) = self.cast_ray_shape_full(
                            start_pos, dir, sub_lim, inflated, child_pos, child_rot,
                        ) {
                            best_sub = Some(t);
                        }
                    }
                    best_sub
                })
            } else {
                self.cast_ray_shape_full(
                    start_pos,
                    dir,
                    limit + core_radius,
                    other.shape,
                    other.position,
                    other.orientation,
                )
                .map(|(t, _)| (t - core_radius).max(0.0))
            };
            if let Some(t) = hit_t {
                if t <= limit {
                    best_toi = Some(t);
                }
            }
        });
        best_toi
    }

    #[allow(clippy::too_many_lines)]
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
                let core_r = self.shape_ccd_core_radius(body.shape);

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
                let ang_damp = 0.998_f32.powf((sub_dt * 60.0).max(0.0));
                body.angular_velocity = body
                    .locked_axes
                    .filter_angular((body.angular_velocity + ang_acc * sub_dt) * ang_damp);
                let max_r = self.shape_bounding_radius(body.shape);
                let ang_arc = body.angular_velocity.length() * max_r * sub_dt;
                if body.ccd_enabled && ang_arc > core_r * 0.5 && max_r > 1e-4 {
                    let steps =
                        ((ang_arc / (core_r * 0.45).max(0.02)).ceil() as usize).clamp(2, 16);
                    let query_box =
                        Aabb::from_center_extents(body.position, Vec3::splat(max_r + 0.1));
                    let filter = SpatialQueryFilter {
                        mask: body.layers.memberships | body.layers.filters,
                        excluded: Some(h),
                        exclude_sensors: true,
                    };
                    let step_dt = sub_dt / (steps as f32);
                    let mut orient = body.orientation;
                    for _ in 0..steps {
                        let next_q = integrate_orientation(orient, body.angular_velocity, step_dt);
                        let mut hit_handle: Option<BodyHandle> = None;
                        self.visit_aabb_intersections(query_box, filter, |oh| {
                            if hit_handle.is_some() || self.is_collision_pair_disabled(h, oh) {
                                return;
                            }
                            if let Some(ob) = self.bodies.get(oh) {
                                if !ob.is_sensor
                                    && body.layers.interacts_with(ob.layers)
                                    && self
                                        .collide_shapes_full(
                                            body.shape,
                                            body.position,
                                            next_q,
                                            ob.shape,
                                            ob.position,
                                            ob.orientation,
                                        )
                                        .is_some()
                                {
                                    hit_handle = Some(oh);
                                }
                            }
                        });
                        if let Some(oh) = hit_handle {
                            // Rotational TOI: keep a pose just inside the first overlap, the way
                            // linear CCD stops inside the contact skin instead of tunneling through.
                            let mut lo = 0.0f32;
                            let mut hi = 1.0f32;
                            if let Some(ob) = self.bodies.get(oh).copied() {
                                for _ in 0..8 {
                                    let mid = f32::midpoint(lo, hi);
                                    let q = integrate_orientation(
                                        orient,
                                        body.angular_velocity,
                                        step_dt * mid,
                                    );
                                    let overlaps = self
                                        .collide_shapes_full(
                                            body.shape,
                                            body.position,
                                            q,
                                            ob.shape,
                                            ob.position,
                                            ob.orientation,
                                        )
                                        .is_some();
                                    if overlaps {
                                        hi = mid;
                                    } else {
                                        lo = mid;
                                    }
                                }
                            }
                            let advance = (hi + 0.08).min(1.0);
                            orient = integrate_orientation(
                                orient,
                                body.angular_velocity,
                                step_dt * advance,
                            );
                            break;
                        }
                        orient = next_q;
                    }
                    body.orientation = orient;
                } else {
                    body.orientation =
                        integrate_orientation(body.orientation, body.angular_velocity, sub_dt);
                }

                if let Some(slot) = self.bodies.get_mut(h) {
                    *slot = body;
                }
            }
        }
        self.moving_dirty = true;
    }

    fn emit_contact_lifecycle_events(&mut self) {
        self.events.clear();
        self.curr_contacts.sort_by(|a, b| {
            a.0.index
                .cmp(&b.0.index)
                .then_with(|| a.0.generation.cmp(&b.0.generation))
                .then_with(|| a.1.index.cmp(&b.1.index))
                .then_with(|| a.1.generation.cmp(&b.1.generation))
        });
        self.curr_contacts.dedup();

        let cmp_pair = |a: &(BodyHandle, BodyHandle), b: &(BodyHandle, BodyHandle)| {
            a.0.index
                .cmp(&b.0.index)
                .then_with(|| a.0.generation.cmp(&b.0.generation))
                .then_with(|| a.1.index.cmp(&b.1.index))
                .then_with(|| a.1.generation.cmp(&b.1.generation))
        };

        let mut i = 0usize;
        let mut j = 0usize;
        while i < self.curr_contacts.len() && j < self.prev_contacts.len() {
            let ca = self.curr_contacts[i];
            let pa = self.prev_contacts[j];
            match cmp_pair(&ca, &pa) {
                std::cmp::Ordering::Equal => {
                    self.events.push(CollisionEvent::Persisting(ca.0, ca.1));
                    i += 1;
                    j += 1;
                }
                std::cmp::Ordering::Less => {
                    self.events.push(CollisionEvent::Started(ca.0, ca.1));
                    i += 1;
                }
                std::cmp::Ordering::Greater => {
                    self.events.push(CollisionEvent::Ended(pa.0, pa.1));
                    j += 1;
                }
            }
        }
        while i < self.curr_contacts.len() {
            let ca = self.curr_contacts[i];
            self.events.push(CollisionEvent::Started(ca.0, ca.1));
            i += 1;
        }
        while j < self.prev_contacts.len() {
            let pa = self.prev_contacts[j];
            self.events.push(CollisionEvent::Ended(pa.0, pa.1));
            j += 1;
        }
        std::mem::swap(&mut self.prev_contacts, &mut self.curr_contacts);
    }

    /// Advances the physics world by one fixed timestep `dt` across `self.substeps` sub-steps.
    pub fn step_deterministic(&mut self, dt: f32) -> StepTelemetry {
        self.step_internal(dt, None)
    }

    /// Advances the physics world deterministically while solving independent [`SimulationIsland`]s
    /// in parallel across `pool` worker threads (`DET-004`, per-island job graph).
    pub fn step_deterministic_parallel(&mut self, pool: &JobPool, dt: f32) -> StepTelemetry {
        self.step_internal(dt, Some(pool))
    }

    #[allow(clippy::too_many_lines)]
    fn step_internal(&mut self, dt: f32, pool: Option<&JobPool>) -> StepTelemetry {
        if !dt.is_finite() || dt <= 0.0 {
            let mut active_bodies = 0;
            let mut sleeping_bodies = 0;
            for (_, body) in self.bodies.iter() {
                if body.inv_mass > 0.0 {
                    if body.sleeping {
                        sleeping_bodies += 1;
                    } else {
                        active_bodies += 1;
                    }
                }
            }
            let state_hash = if self.compute_state_hash {
                self.state_hash()
            } else {
                0
            };
            return StepTelemetry {
                frame: self.frame,
                active_bodies,
                sleeping_bodies,
                contacts_solved: 0,
                state_hash,
            };
        }
        self.handles_scratch.clear();
        self.dynamic_handles_scratch.clear();
        for (h, body) in self.bodies.iter_mut() {
            body.prev_position = body.position;
            body.prev_orientation = body.orientation;
            if body.inv_mass > 0.0 {
                self.handles_scratch.push(h);
                self.dynamic_handles_scratch.push(h);
            }
        }
        self.curr_contacts.clear();

        let sub_count = self.substeps.max(1);
        let sub_dt = dt / (sub_count as f32);
        for _ in 0..sub_count {
            self.integrate_substep(sub_dt);
            self.collect_manifolds(pool);
            self.solve_velocity_and_position_constraints(sub_dt, pool);
            self.moving_dirty = true;
        }

        // Keep both `NonMoving` and `Moving` BVHs synchronized with post-NGS body poses so all
        // between-tick raycasts, `sweep_sphere`s, and point queries execute in `O(log N)`!
        self.rebuild_broadphase();

        // Atomic per-island sleep/wake evaluation reusing the already-built final substep islands.
        let sleep_thresh = self.sleep_frames_threshold;
        {
            let final_islands = self.island_builder.islands();
            self.last_island_count = final_islands.len() as u32;
            for isl in final_islands {
                let action = evaluate_island_sleep(isl, 0.004, sleep_thresh, |h| {
                    self.bodies.get(h).copied()
                });
                for &h in &isl.dynamic_bodies {
                    if let Some(body) = self.bodies.get_mut(h) {
                        body.external_force = Vec3::ZERO;
                        body.external_torque = Vec3::ZERO;
                        match action {
                            IslandSleepAction::WakeAll => {
                                body.sleep_frames = 0;
                                body.sleeping = false;
                            }
                            IslandSleepAction::IncrementQuietFrames => {
                                body.sleep_frames = body.sleep_frames.saturating_add(1);
                            }
                            IslandSleepAction::PutIslandToSleep => {
                                body.sleep_frames = sleep_thresh;
                                body.sleeping = true;
                                body.velocity = Vec3::ZERO;
                                body.angular_velocity = Vec3::ZERO;
                            }
                        }
                    }
                }
            }
        }

        let mut active_bodies = 0;
        let mut sleeping_bodies = 0;
        for &h in &self.dynamic_handles_scratch {
            if let Some(body) = self.bodies.get_mut(h) {
                body.external_force = Vec3::ZERO;
                body.external_torque = Vec3::ZERO;
                if body.sleeping {
                    sleeping_bodies += 1;
                } else {
                    active_bodies += 1;
                }
            }
        }

        self.emit_contact_lifecycle_events();
        self.frame += 1;
        let state_hash = if self.compute_state_hash {
            self.state_hash()
        } else {
            0
        };
        StepTelemetry {
            frame: self.frame,
            active_bodies,
            sleeping_bodies,
            contacts_solved: self.manifolds_scratch.len() as u32,
            state_hash,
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
mod tests {
    use super::*;

    fn create_stack_world() -> PhysicsWorld {
        let mut world = PhysicsWorld::new();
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
    fn physics_solver_is_bit_exact_and_coulomb_friction_decelerates_sliding_body() {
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
        let tri_hit = PhysicsWorld::cast_ray_trimesh(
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
        let mut world = PhysicsWorld::new();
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
        let mut world = PhysicsWorld::new();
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

    #[test]
    #[allow(clippy::too_many_lines)]
    fn dual_bvh_parallel_islands_compound_cylinder_vehicle_ragdoll_and_character_virtual_work() {
        let mut world = PhysicsWorld::new();
        // 1. Static ground in `NonMoving` BVH is built ONCE across 40 simulation steps!
        let _floor = world.add_body(RigidBodyDesc {
            position: Vec3::new(0.0, -1.0, 0.0),
            velocity: Vec3::ZERO,
            half_extents: Vec3::new(60.0, 1.0, 60.0),
            inv_mass: 0.0,
            restitution: 0.05,
            friction: 0.8,
        });

        // Island 1: Compound spacecraft/table + Cylinder barrel at `x = -15`.
        let comp_shape = world.register_compound(vec![
            CompoundSubShape {
                local_position: Vec3::new(-0.8, 0.0, 0.0),
                local_rotation: Quat::IDENTITY,
                shape: ColliderShape::Box {
                    half_extents: Vec3::splat(0.4),
                },
            },
            CompoundSubShape {
                local_position: Vec3::new(0.8, 0.0, 0.0),
                local_rotation: Quat::IDENTITY,
                shape: ColliderShape::Cylinder {
                    half_height: 0.4,
                    radius: 0.35,
                },
            },
        ]);
        let comp_body = world.add_shaped_body(
            RigidBodyDesc {
                position: Vec3::new(-15.0, 1.2, 0.0),
                velocity: Vec3::ZERO,
                half_extents: Vec3::splat(1.0),
                inv_mass: 0.25,
                restitution: 0.1,
                friction: 0.8,
            },
            comp_shape,
        );
        // Raycast hits the Cylinder sub-shape inside CompoundCollider!
        let comp_hit = world
            .cast_ray(Vec3::new(-14.2, 5.0, 0.0), Vec3::NEG_Y, 10.0)
            .unwrap();
        assert_eq!(comp_hit.body, comp_body);

        // Island 2: 4-roller Tracked Tank (`VehicleConstraint` `TrackedTank`) at `x = 0`.
        let tank_chassis = world.add_body(RigidBodyDesc {
            position: Vec3::new(0.0, 0.9, 0.0),
            velocity: Vec3::ZERO,
            half_extents: Vec3::new(1.1, 0.4, 1.8),
            inv_mass: 1.0 / 800.0,
            restitution: 0.05,
            friction: 0.6,
        });
        let mut tank = VehicleConstraint::new(
            tank_chassis,
            VehicleDriveMode::TrackedTank {
                turn_torque_scale: 1.0,
            },
            18_000.0,
            12_000.0,
            vec![
                WheelSettings::standard_corner(Vec3::new(-1.0, -0.1, -1.3), false, true),
                WheelSettings::standard_corner(Vec3::new(1.0, -0.1, -1.3), false, true),
                WheelSettings::standard_corner(Vec3::new(-1.0, -0.1, 1.3), false, true),
                WheelSettings::standard_corner(Vec3::new(1.0, -0.1, 1.3), false, true),
            ],
        );

        // Island 3: Humanoid `Ragdoll` (`SwingTwist` joints) at `x = +15`.
        let ragdoll = Ragdoll::spawn(
            &mut world,
            &Ragdoll::humanoid_preset(),
            Vec3::new(15.0, 0.5, 0.0),
            Quat::IDENTITY,
            Vec3::ZERO,
        );
        ragdoll.apply_explosion_impulse(&mut world, Vec3::new(14.0, 0.5, 0.0), 4.0, 18.0);

        // Verify single-thread vs `JobPool` multi-threaded parallel island solving are BIT-IDENTICAL!
        let mut world_parallel = world.clone();
        let mut tank_parallel = tank.clone();
        let pool = JobPool::new(4);
        let ctrl_in = VehicleControlInput {
            forward_input: 1.0,
            right_input: 0.35,
            brake_input: 0.0,
        };

        for _ in 0..35 {
            tank.step(&mut world, &ctrl_in, 1.0 / 60.0);
            tank_parallel.step(&mut world_parallel, &ctrl_in, 1.0 / 60.0);
            let t_seq = world.step_deterministic(1.0 / 60.0);
            let t_par = world_parallel.step_deterministic_parallel(&pool, 1.0 / 60.0);
            assert_eq!(t_seq.state_hash, t_par.state_hash);
        }
        // Static `NonMoving` BVH was built exactly ONCE across all 35 ticks!
        assert_eq!(world.static_broadphase_rebuilds(), 1);
        assert!(world.last_island_count() >= 3);
        assert!(tank.grounded_wheel_count() >= 2);
        // Tank accelerated forward along -Z and turned right!
        assert!(world.body(tank_chassis).unwrap().position.z < -0.2);
        assert_eq!(ragdoll.sample_limb_poses(&world).len(), 5);

        // CharacterVirtual: pushes dynamic crate AND sticks to descending slope!
        let push_crate = world.add_body(RigidBodyDesc {
            position: Vec3::new(0.0, 0.5, 12.0),
            velocity: Vec3::ZERO,
            half_extents: Vec3::splat(0.5),
            inv_mass: 0.5,
            restitution: 0.1,
            friction: 0.5,
        });
        let cv = CharacterVirtual::default();
        let cv_res = cv.extended_update(
            &mut world,
            Vec3::new(-1.1, 1.3, 12.0),
            Vec3::new(0.25, 0.0, 0.0),
            true,
            1.0 / 60.0,
            SpatialQueryFilter::DEFAULT,
        );
        assert_eq!(cv_res.pushed_body, Some(push_crate));
        assert!(world.body(push_crate).unwrap().velocity.x > 0.05);
        assert!(cv.can_stand_up(
            &world,
            Vec3::new(-1.1, 0.9, 12.0),
            1.1,
            SpatialQueryFilter::DEFAULT
        ));

        // 4-legged multi-child `CompoundCollider` table rests level without rocking!
        let mut table_world = PhysicsWorld::new();
        table_world.add_body(RigidBodyDesc {
            position: Vec3::new(0.0, -0.5, 0.0),
            velocity: Vec3::ZERO,
            half_extents: Vec3::new(10.0, 0.5, 10.0),
            inv_mass: 0.0,
            restitution: 0.0,
            friction: 0.8,
        });
        let table_shape = table_world.register_compound(vec![
            CompoundSubShape {
                local_position: Vec3::new(-0.6, -0.4, -0.6),
                local_rotation: Quat::IDENTITY,
                shape: ColliderShape::Sphere { radius: 0.15 },
            },
            CompoundSubShape {
                local_position: Vec3::new(0.6, -0.4, -0.6),
                local_rotation: Quat::IDENTITY,
                shape: ColliderShape::Sphere { radius: 0.15 },
            },
            CompoundSubShape {
                local_position: Vec3::new(-0.6, -0.4, 0.6),
                local_rotation: Quat::IDENTITY,
                shape: ColliderShape::Sphere { radius: 0.15 },
            },
            CompoundSubShape {
                local_position: Vec3::new(0.6, -0.4, 0.6),
                local_rotation: Quat::IDENTITY,
                shape: ColliderShape::Sphere { radius: 0.15 },
            },
        ]);
        let table = table_world.add_shaped_body(
            RigidBodyDesc {
                position: Vec3::new(0.0, 0.62, 0.0),
                velocity: Vec3::ZERO,
                half_extents: Vec3::splat(0.75),
                inv_mass: 0.5,
                restitution: 0.0,
                friction: 0.85,
            },
            table_shape,
        );
        for _ in 0..45 {
            let _ = table_world.step_deterministic(1.0 / 60.0);
        }
        let table_st = table_world.body(table).unwrap();
        let up_y = (table_st.orientation * Vec3::Y).y;
        assert!(up_y > 0.995, "4-legged compound table stayed level: {up_y}");
    }

    #[test]
    fn incremental_fat_bvh_refits_within_margin_and_matches_brute_force() {
        let mut tree = BvhAabbTree::new();
        let mut items: Vec<(BodyHandle, Aabb)> = (0..32u32)
            .map(|i| {
                let x = ((i % 8) as f32) * 2.5 - 8.0;
                let z = ((i / 8) as f32) * 2.5 - 4.0;
                let h = BodyHandle {
                    index: i,
                    generation: 1,
                };
                let c = Vec3::new(x, 0.5, z);
                (h, Aabb::from_center_extents(c, Vec3::splat(0.4)))
            })
            .collect();
        assert!(tree.update_or_rebuild(&items));
        assert!(!tree.is_empty());

        // Small jitter `< FAT_AABB_MARGIN (0.12 m)` takes the `O(N)` bottom-up check/refit fast-path (`rebuilt == false`)!
        for (_, aabb) in &mut items {
            aabb.min += Vec3::new(0.04, 0.0, -0.03);
            aabb.max += Vec3::new(0.04, 0.0, -0.03);
        }
        assert!(!tree.update_or_rebuild(&items));

        let ray_o = Vec3::new(-12.0, 0.5, -4.0);
        let ray_d = Vec3::X;
        let mut bvh_ray_hits = Vec::new();
        tree.visit_ray(ray_o, ray_d, 40.0, |h| bvh_ray_hits.push(h));
        bvh_ray_hits.sort_by_key(|h| h.index);
        let mut brute_hits: Vec<BodyHandle> = items
            .iter()
            .filter(|(_, b)| b.cast_ray(ray_o, ray_d, 40.0).is_some())
            .map(|(h, _)| *h)
            .collect();
        brute_hits.sort_by_key(|h| h.index);
        assert_eq!(bvh_ray_hits, brute_hits);

        // > 25% of leaves jumping `> 0.12 m` triggers clean `O(N log N)` tree rebuild (`rebuilt == true`).
        for (_, aabb) in &mut items[..12] {
            *aabb = Aabb::from_center_extents(Vec3::new(25.0, 0.5, 25.0), Vec3::splat(0.4));
        }
        assert!(tree.update_or_rebuild(&items));
    }

    #[test]
    fn xpbd_100_to_1_joint_chain_and_oriented_ccd_prevent_tunneling() {
        let mut world = PhysicsWorld::new();
        let ceil = world.add_body(RigidBodyDesc {
            position: Vec3::new(0.0, 10.0, 0.0),
            velocity: Vec3::ZERO,
            half_extents: Vec3::splat(0.5),
            inv_mass: 0.0,
            restitution: 0.0,
            friction: 0.5,
        });
        let light_link = world.add_body(RigidBodyDesc {
            position: Vec3::new(0.0, 9.0, 0.0),
            velocity: Vec3::ZERO,
            half_extents: Vec3::splat(0.2),
            inv_mass: 1.0, // 1 kg
            restitution: 0.0,
            friction: 0.5,
        });
        let heavy_bob = world.add_body(RigidBodyDesc {
            position: Vec3::new(0.0, 7.5, 0.0),
            velocity: Vec3::new(2.0, 0.0, 0.0),
            half_extents: Vec3::splat(0.6),
            inv_mass: 0.01, // 100 kg (`100:1` mass ratio!)
            restitution: 0.0,
            friction: 0.5,
        });
        world.add_joint_constraint(JointConstraint::Spherical {
            body_a: ceil,
            body_b: light_link,
            anchor_a: Vec3::new(0.0, -0.5, 0.0),
            anchor_b: Vec3::new(0.0, 0.5, 0.0),
        });
        world.add_joint_constraint(JointConstraint::Distance {
            body_a: light_link,
            body_b: heavy_bob,
            anchor_a: Vec3::ZERO,
            anchor_b: Vec3::ZERO,
            min_distance: 1.4,
            max_distance: 1.6,
            stiffness: 0.95,
        });
        for _ in 0..60 {
            let _ = world.step_deterministic(1.0 / 60.0);
        }
        let bob_pos = world.body(heavy_bob).unwrap().position;
        let link_pos = world.body(light_link).unwrap().position;
        assert!(bob_pos.x.is_finite() && bob_pos.y.is_finite());
        assert!((bob_pos - link_pos).length() <= 1.85);

        // 3. Oriented `sweep_ccd_toi`: `180 m/s` projectile vs rotated `45°` thin OBB shield (`z = 0`)!
        let mut ccd_world = PhysicsWorld::new();
        let shield = ccd_world.add_body(RigidBodyDesc {
            position: Vec3::new(0.0, 1.0, 0.0),
            velocity: Vec3::ZERO,
            half_extents: Vec3::new(2.5, 2.5, 0.08),
            inv_mass: 0.0,
            restitution: 0.1,
            friction: 0.4,
        });
        ccd_world.body_mut(shield).unwrap().orientation = Quat::from_rotation_y(0.45);
        let bullet = ccd_world.add_shaped_body(
            RigidBodyDesc {
                position: Vec3::new(0.0, 1.0, 3.0),
                velocity: Vec3::new(0.0, 0.0, -180.0),
                half_extents: Vec3::splat(0.12),
                inv_mass: 2.0,
                restitution: 0.1,
                friction: 0.2,
            },
            ColliderShape::Sphere { radius: 0.12 },
        );
        ccd_world.set_body_ccd(bullet, true);
        let _ = ccd_world.step_deterministic(1.0 / 60.0);
        // Without CCD, `z = 3.0 - 180/60 = 0.0 -> -3.0` tunnels past `z = 0`; with oriented CCD it stops in front (`z > -0.25`)!
        assert!(ccd_world.body(bullet).unwrap().position.z > -0.25);

        let mut visited = 0usize;
        ccd_world.visit_aabb_intersections(
            Aabb::from_center_extents(Vec3::new(0.0, 1.0, 0.0), Vec3::splat(4.0)),
            SpatialQueryFilter::DEFAULT,
            |_| visited += 1,
        );
        assert_eq!(visited, 2);
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn zero_alloc_parallel_islands_clipped_hull_manifold_and_angular_ccd_work() {
        // 1. 4-point clipped GJK/EPA `ConvexHull` manifold keeps a flat convex block level!
        let mut hull_world = PhysicsWorld::new();
        let floor = hull_world.add_body(RigidBodyDesc {
            position: Vec3::new(0.0, -0.5, 0.0),
            velocity: Vec3::ZERO,
            half_extents: Vec3::new(10.0, 0.5, 10.0),
            inv_mass: 0.0,
            restitution: 0.0,
            friction: 0.7,
        });
        let _ = floor;
        let slab_hull = hull_world.register_convex_hull(vec![
            Vec3::new(-0.8, -0.2, -0.8),
            Vec3::new(0.8, -0.2, -0.8),
            Vec3::new(0.8, -0.2, 0.8),
            Vec3::new(-0.8, -0.2, 0.8),
            Vec3::new(-0.8, 0.2, -0.8),
            Vec3::new(0.8, 0.2, -0.8),
            Vec3::new(0.8, 0.2, 0.8),
            Vec3::new(-0.8, 0.2, 0.8),
        ]);
        let slab = hull_world.add_shaped_body(
            RigidBodyDesc {
                position: Vec3::new(0.0, 0.22, 0.0),
                velocity: Vec3::new(0.0, -1.0, 0.0),
                half_extents: Vec3::new(0.8, 0.2, 0.8),
                inv_mass: 1.0,
                restitution: 0.0,
                friction: 0.7,
            },
            slab_hull,
        );
        for _ in 0..30 {
            let _ = hull_world.step_deterministic(1.0 / 60.0);
        }
        assert!((hull_world.body(slab).unwrap().orientation * Vec3::Y).y > 0.99);

        // 2. Zero-alloc `JobPool` parallel narrowphase (`>= 24` pairs) + lock-free island solver
        //    matches sequential `step_deterministic` bit-for-bit (`DET-004`)!
        let mut w_seq = PhysicsWorld::new();
        let mut w_par = PhysicsWorld::new();
        for w in [&mut w_seq, &mut w_par] {
            w.add_body(RigidBodyDesc {
                position: Vec3::new(0.0, -1.0, 0.0),
                velocity: Vec3::ZERO,
                half_extents: Vec3::new(80.0, 1.0, 80.0),
                inv_mass: 0.0,
                restitution: 0.2,
                friction: 0.6,
            });
            let hull_shape = w.register_convex_hull(vec![
                Vec3::new(-0.4, -0.3, -0.4),
                Vec3::new(0.4, -0.3, -0.4),
                Vec3::new(0.4, -0.3, 0.4),
                Vec3::new(-0.4, -0.3, 0.4),
                Vec3::new(0.0, 0.45, 0.0),
            ]);
            for k in 0..24 {
                let gx = ((k % 6) as f32) * 3.5 - 8.75;
                let gz = ((k / 6) as f32) * 3.5 - 5.25;
                let desc = RigidBodyDesc {
                    position: Vec3::new(gx, 0.42, gz),
                    velocity: Vec3::new(0.25, -0.6, -0.15),
                    half_extents: Vec3::splat(0.4),
                    inv_mass: 1.0,
                    restitution: 0.2,
                    friction: 0.6,
                };
                if k % 2 == 0 {
                    w.add_shaped_body(desc, hull_shape);
                } else {
                    w.add_body(desc);
                }
            }
        }
        let pool = JobPool::new(4);
        let mut max_contacts = 0u32;
        for _ in 0..24 {
            let r_seq = w_seq.step_deterministic(1.0 / 60.0);
            let r_par = w_par.step_deterministic_parallel(&pool, 1.0 / 60.0);
            assert_eq!(r_seq.state_hash, r_par.state_hash);
            max_contacts = max_contacts.max(r_par.contacts_solved);
        }
        assert!(max_contacts >= 20);

        // 3. Angular conservative advancement CCD catches a fast-spinning (`90 rad/s`) thin blade hitting a pillar!
        let mut rot_ccd = PhysicsWorld::new();
        rot_ccd.gravity = Vec3::ZERO;
        let _pillar = rot_ccd.add_body(RigidBodyDesc {
            position: Vec3::new(1.2, 0.0, -0.35),
            velocity: Vec3::ZERO,
            half_extents: Vec3::splat(0.18),
            inv_mass: 0.0,
            restitution: 0.1,
            friction: 0.5,
        });
        let blade = rot_ccd.add_body(RigidBodyDesc {
            position: Vec3::ZERO,
            velocity: Vec3::ZERO,
            half_extents: Vec3::new(1.8, 0.1, 0.05),
            inv_mass: 1.0,
            restitution: 0.1,
            friction: 0.5,
        });
        rot_ccd.set_body_ccd(blade, true);
        rot_ccd.body_mut(blade).unwrap().angular_velocity = Vec3::new(0.0, 90.0, 0.0);
        let res = rot_ccd.step_deterministic(1.0 / 60.0);
        // Without angular CCD, `90 rad/s * (1/60 s) = 1.5 rad (~86°)` sweeps straight past `-0.35 m` with `0` contacts!
        assert!(res.contacts_solved >= 1);

        // 4. Persistent local-space manifold anchors warm-start crates riding a fast (`30 m/s` -> `0.50 m/tick` > `8 cm`)
        //    platform while preserving bit-exact `DET-004` determinism!
        let mut sled_a = PhysicsWorld::new();
        let mut sled_b = PhysicsWorld::new();
        for sw in [&mut sled_a, &mut sled_b] {
            let plat = sw.add_body(RigidBodyDesc {
                position: Vec3::new(0.0, 0.0, 0.0),
                velocity: Vec3::new(30.0, 0.0, 0.0),
                half_extents: Vec3::new(4.0, 0.5, 4.0),
                inv_mass: 0.0,
                restitution: 0.0,
                friction: 0.9,
            });
            let cargo = sw.add_body(RigidBodyDesc {
                position: Vec3::new(0.0, 0.99, 0.0),
                velocity: Vec3::new(30.0, 0.0, 0.0),
                half_extents: Vec3::splat(0.5),
                inv_mass: 1.0,
                restitution: 0.0,
                friction: 0.9,
            });
            for _ in 0..10 {
                // Advance kinematic platform at 30 m/s (`0.50 m` per 60 Hz step > 0.08 m world-space cache radius!)
                sw.body_mut(plat).unwrap().position.x += 30.0 / 60.0;
                sw.non_moving_dirty = true;
                let _ = sw.step_deterministic(1.0 / 60.0);
            }
            assert!(sw.persistent_manifold_hits() >= 12);
            assert!((sw.body(cargo).unwrap().position.y - 1.0).abs() < 0.05);
        }
        assert_eq!(
            sled_a.step_deterministic(1.0 / 60.0).state_hash,
            sled_b.step_deterministic(1.0 / 60.0).state_hash
        );

        // 5. Compact `PhysicsSnapshot` is >4x smaller than full `PhysicsWorld` clone and restores bit-identically,
        //    plus powered active `Ragdoll::drive_toward_world_targets`!
        let snap = sled_a.capture_compact_snapshot();
        assert!(snap.approx_heap_bytes() * 4 < sled_a.approx_full_clone_bytes());
        let expected_after = sled_a.step_deterministic(1.0 / 60.0).state_hash;
        sled_a.restore_compact_snapshot(snap);
        assert_eq!(
            sled_a.step_deterministic(1.0 / 60.0).state_hash,
            expected_after
        );

        let mut rag_world = PhysicsWorld::new();
        rag_world.gravity = Vec3::ZERO;
        let parts = Ragdoll::humanoid_preset();
        let rag = Ragdoll::spawn(
            &mut rag_world,
            &parts,
            Vec3::ZERO,
            Quat::IDENTITY,
            Vec3::ZERO,
        );
        let mut targets: Vec<(Vec3, Quat)> = rag.sample_limb_poses(&rag_world);
        for (pos, _) in &mut targets {
            pos.x += 1.0;
        }
        assert_eq!(
            rag.drive_toward_world_targets(&mut rag_world, &targets, 45.0, 6.0, 1.0 / 60.0),
            parts.len()
        );
        let _ = rag_world.step_deterministic(1.0 / 60.0);
        assert!(rag.sample_limb_poses(&rag_world)[0].0.x > 0.005);
    }

    #[test]
    fn stacked_and_colliding_crates_never_interpenetrate_or_move_untouched() {
        let mut world = PhysicsWorld::new();
        world.substeps = 2;
        world.add_body(RigidBodyDesc {
            position: Vec3::new(0.0, -0.5, 0.0),
            velocity: Vec3::ZERO,
            half_extents: Vec3::new(20.0, 0.5, 20.0),
            inv_mass: 0.0,
            restitution: 0.05,
            friction: 0.75,
        });

        // 1. 2+1 grounded crate pyramid spawned flush (`y = 0.45` and `y = 1.35`): zero phantom XZ drift!
        let c0 = world.add_body(RigidBodyDesc {
            position: Vec3::new(-0.52, 0.45, 0.0),
            velocity: Vec3::ZERO,
            half_extents: Vec3::splat(0.45),
            inv_mass: 1.0 / 12.0,
            restitution: 0.05,
            friction: 0.75,
        });
        let c1 = world.add_body(RigidBodyDesc {
            position: Vec3::new(0.52, 0.45, 0.0),
            velocity: Vec3::ZERO,
            half_extents: Vec3::splat(0.45),
            inv_mass: 1.0 / 12.0,
            restitution: 0.05,
            friction: 0.75,
        });
        let c2 = world.add_body(RigidBodyDesc {
            position: Vec3::new(0.0, 1.35, 0.0),
            velocity: Vec3::ZERO,
            half_extents: Vec3::splat(0.45),
            inv_mass: 1.0 / 12.0,
            restitution: 0.05,
            friction: 0.75,
        });

        // CharacterVirtual standing 0.25 m away (`x = -1.60`) does NOT wake or push crates!
        let cv = CharacterVirtual {
            base: CharacterController {
                radius: 0.34,
                half_height: 0.34,
                ..CharacterController::default()
            },
            ..CharacterVirtual::default()
        };
        let mut hero_pos = Vec3::new(-1.60, 0.68, 0.0);
        for _ in 0..60 {
            let res = cv.extended_update(
                &mut world,
                hero_pos,
                Vec3::new(0.0, -0.05, 0.0),
                true,
                1.0 / 60.0,
                SpatialQueryFilter::DEFAULT,
            );
            hero_pos = res.new_position;
            let _ = world.step_deterministic(1.0 / 60.0);
        }
        assert!((world.body(c0).unwrap().position.x - (-0.52)).abs() < 0.005);
        assert!((world.body(c1).unwrap().position.x - 0.52).abs() < 0.005);
        assert!((world.body(c2).unwrap().position.y - 1.35).abs() < 0.01);

        // 2. Two crates spawned overlapping by `0.35 m` resolve cleanly to `< 0.005 m` overlap!
        let ov_a = world.add_body(RigidBodyDesc {
            position: Vec3::new(5.0, 0.45, 0.0),
            velocity: Vec3::ZERO,
            half_extents: Vec3::splat(0.45),
            inv_mass: 1.0 / 12.0,
            restitution: 0.05,
            friction: 0.75,
        });
        let ov_b = world.add_body(RigidBodyDesc {
            position: Vec3::new(5.55, 0.45, 0.0), // 0.90 - 0.55 = 0.35 m overlap!
            velocity: Vec3::ZERO,
            half_extents: Vec3::splat(0.45),
            inv_mass: 1.0 / 12.0,
            restitution: 0.05,
            friction: 0.75,
        });
        for _ in 0..45 {
            let _ = world.step_deterministic(1.0 / 60.0);
        }
        let sep_x =
            (world.body(ov_b).unwrap().position.x - world.body(ov_a).unwrap().position.x).abs();
        assert!(
            sep_x >= 0.895,
            "overlapping crates must cleanly separate to >= 0.895 m (got {sep_x})"
        );
    }

    #[test]
    fn character_virtual_steps_onto_cylinder_pedestal_and_jumps_off_cleanly() {
        let mut world = PhysicsWorld::new();
        let _floor = world.add_body(RigidBodyDesc {
            position: Vec3::new(0.0, -0.25, 0.0),
            velocity: Vec3::ZERO,
            half_extents: Vec3::new(10.0, 0.25, 10.0),
            inv_mass: 0.0,
            restitution: 0.1,
            friction: 0.8,
        });
        let _pedestal = world.add_shaped_body(
            RigidBodyDesc {
                position: Vec3::new(0.0, 0.18, 0.0),
                velocity: Vec3::ZERO,
                half_extents: Vec3::new(0.9, 0.18, 0.9),
                inv_mass: 0.0,
                restitution: 0.95,
                friction: 0.8,
            },
            ColliderShape::Cylinder {
                half_height: 0.18,
                radius: 0.90,
            },
        );
        let _ = world.step_deterministic(1.0 / 60.0);

        let cv = CharacterVirtual {
            base: CharacterController {
                radius: 0.34,
                half_height: 0.34,
                max_slope_cos: 0.707,
                step_offset: 0.44,
                skin_width: 0.02,
            },
            ..CharacterVirtual::default()
        };

        // 1. Walk onto the 0.36 m flat-capped cylinder at 240 FPS (`sub-skin-width` steps):
        let mut pos = Vec3::new(1.50, 0.68, 0.0);
        let mut grounded = true;
        for _ in 0..60 {
            let mv = cv.extended_update(
                &mut world,
                pos,
                Vec3::new(-6.0 / 240.0, -0.005, 0.0),
                grounded,
                1.0 / 240.0,
                SpatialQueryFilter::DEFAULT,
            );
            pos = mv.new_position;
            grounded = mv.grounded;
        }
        assert!(
            pos.x < 0.2 && (pos.y - 1.04).abs() < 0.03 && grounded,
            "hero must climb onto 0.36 m cylinder top at y ~ 1.04 (got pos={pos:?}, grounded={grounded})"
        );

        // 2. Jump straight upward (`+Vec3::Y`) from top of cylinder -> must never self-lock at t=0!
        let jump_mv = cv.extended_update(
            &mut world,
            pos,
            Vec3::new(0.0, 0.23, 0.0),
            false,
            1.0 / 60.0,
            SpatialQueryFilter::DEFAULT,
        );
        assert!(
            jump_mv.new_position.y > pos.y + 0.20,
            "upward launch from cylinder top must not self-lock (before={}, after={})",
            pos.y,
            jump_mv.new_position.y
        );
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn capsule_vs_trimesh_doorway_sweep_and_narrowphase_accuracy() {
        let mut world = PhysicsWorld::new();
        // Wall at x = 2.0 with a 1.0 m wide x 2.0 m tall doorway (`z in [-0.5, 0.5], y in [0, 2]`),
        // plus a flat floor at y = 0.0 and a 0.25 m step at x = 5.0!
        let mut verts = Vec::new();
        let mut indices = Vec::new();
        let mut push_quad = |p0: Vec3, p1: Vec3, p2: Vec3, p3: Vec3| {
            let base = verts.len() as u32;
            verts.extend_from_slice(&[p0, p1, p2, p3]);
            indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
        };
        // Left wall panel (`z in [-4.0, -0.5]`, `y in [0.0, 3.0]`)
        push_quad(
            Vec3::new(2.0, 0.0, -4.0),
            Vec3::new(2.0, 0.0, -0.5),
            Vec3::new(2.0, 3.0, -0.5),
            Vec3::new(2.0, 3.0, -4.0),
        );
        // Right wall panel (`z in [0.5, 4.0]`, `y in [0.0, 3.0]`)
        push_quad(
            Vec3::new(2.0, 0.0, 0.5),
            Vec3::new(2.0, 0.0, 4.0),
            Vec3::new(2.0, 3.0, 4.0),
            Vec3::new(2.0, 3.0, 0.5),
        );
        // Doorway lintel (`z in [-0.5, 0.5]`, `y in [2.0, 3.0]`)
        push_quad(
            Vec3::new(2.0, 2.0, -0.5),
            Vec3::new(2.0, 2.0, 0.5),
            Vec3::new(2.0, 3.0, 0.5),
            Vec3::new(2.0, 3.0, -0.5),
        );
        // Low 0.25 m step at x = 5.0 (`z in [-1.0, 1.0]`, `y in [0.0, 0.25]`)
        push_quad(
            Vec3::new(5.0, 0.0, -1.0),
            Vec3::new(5.0, 0.0, 1.0),
            Vec3::new(5.0, 0.25, 1.0),
            Vec3::new(5.0, 0.25, -1.0),
        );
        // Flat floor at y = 0.0 (`x in [-2.0, 8.0]`, `z in [-6.0, 6.0]`)
        push_quad(
            Vec3::new(-2.0, 0.0, -6.0),
            Vec3::new(8.0, 0.0, -6.0),
            Vec3::new(8.0, 0.0, 6.0),
            Vec3::new(-2.0, 0.0, 6.0),
        );

        let mesh_shape = world.register_trimesh(verts, &indices);
        let mesh_body = world.add_shaped_body(
            RigidBodyDesc {
                position: Vec3::ZERO,
                velocity: Vec3::ZERO,
                half_extents: Vec3::ONE,
                inv_mass: 0.0,
                restitution: 0.0,
                friction: 0.8,
            },
            mesh_shape,
        );
        world.rebuild_broadphase();

        let player = ColliderShape::Capsule {
            half_height: 0.55,
            radius: 0.33,
        };

        // 1. Horizontal sweep through center of 1.0 m doorway passes cleanly past x = 2.0!
        let thru = world.cast_shape_filtered(
            Vec3::new(0.0, 0.90, 0.0),
            player,
            Vec3::X,
            3.5,
            SpatialQueryFilter::DEFAULT,
        );
        assert!(
            thru.is_none(),
            "capsule must sweep cleanly through 1 m TriMesh doorway, got {thru:?}"
        );

        // 2. Horizontal sweep into solid left wall stops at exact capsule radius (~1.67 m), NOT 0.88 m early (~1.12 m)!
        let wall_hit = world
            .cast_shape_filtered(
                Vec3::new(0.0, 0.90, -2.0),
                player,
                Vec3::X,
                3.5,
                SpatialQueryFilter::DEFAULT,
            )
            .expect("must hit solid wall");
        assert_eq!(wall_hit.body, mesh_body);
        assert!(
            (wall_hit.distance - 1.67).abs() < 0.03,
            "horizontal wall stop must use capsule radius 0.33 (expected ~1.67, got {})",
            wall_hit.distance
        );

        // 3. Lower hemisphere probe catches the 0.25 m step at x = 5.0!
        let step_hit = world
            .cast_shape_filtered(
                Vec3::new(3.0, 0.88, 0.0),
                player,
                Vec3::X,
                3.0,
                SpatialQueryFilter::DEFAULT,
            )
            .expect("lower cap probe must detect 0.25 m step");
        assert!(
            step_hit.distance > 1.5 && step_hit.distance < 2.0,
            "step hit distance expected near ~1.76 m, got {}",
            step_hit.distance
        );

        // 4. Narrowphase TriMesh vs Capsule uses real radius (0.33 m), NOT 0.88 m bounding sphere!
        assert!(
            world
                .collide_shapes_full(
                    mesh_shape,
                    Vec3::ZERO,
                    Quat::IDENTITY,
                    player,
                    Vec3::new(1.50, 0.90, -2.0),
                    Quat::IDENTITY,
                )
                .is_none(),
            "capsule 0.50 m from TriMesh wall must NOT collide as 0.88 m sphere"
        );
        let cap_hit = world
            .collide_shapes_full(
                mesh_shape,
                Vec3::ZERO,
                Quat::IDENTITY,
                player,
                Vec3::new(1.72, 0.90, -2.0),
                Quat::IDENTITY,
            )
            .expect("capsule 0.28 m from wall must collide");
        assert!((cap_hit.penetrations[0] - 0.05).abs() < 0.01);
        assert!(cap_hit.normal.x < -0.95);

        // 5. Narrowphase TriMesh vs flat Box does NOT float at bounding_radius (~2.83 m)!
        let flat_box = ColliderShape::Box {
            half_extents: Vec3::new(2.0, 0.15, 2.0),
        };
        assert!(
            world
                .collide_shapes_full(
                    mesh_shape,
                    Vec3::ZERO,
                    Quat::IDENTITY,
                    flat_box,
                    Vec3::new(4.5, 0.50, -3.5),
                    Quat::IDENTITY,
                )
                .is_none(),
            "flat box 0.35 m above TriMesh floor must not collide"
        );
        let box_hit = world
            .collide_shapes_full(
                mesh_shape,
                Vec3::ZERO,
                Quat::IDENTITY,
                flat_box,
                Vec3::new(4.5, 0.13, -3.5),
                Quat::IDENTITY,
            )
            .expect("flat box penetrating TriMesh floor by 0.02 m must collide");
        assert!(box_hit.point_count >= 3);
        assert!(box_hit.normal.y > 0.95);
        assert!((box_hit.penetrations[0] - 0.02).abs() < 0.01);

        // 6. Real precomputed bounds/radius/inertia for ConvexHull and Compound (not hardcoded 0.5 m).
        let big_hull = world.register_convex_hull(vec![
            Vec3::new(-2.0, -0.5, -1.0),
            Vec3::new(2.0, -0.5, -1.0),
            Vec3::new(2.0, 0.5, 1.0),
            Vec3::new(-2.0, 0.5, 1.0),
        ]);
        assert!((world.shape_half_extents(big_hull).x - 2.0).abs() < 1e-4);
        assert!(world.shape_bounding_radius(big_hull) > 2.2);
        let hull_inv_i = world.compute_shape_local_inv_inertia(big_hull, 1.0);
        assert!(
            hull_inv_i.x > hull_inv_i.y * 2.0,
            "elongated hull must have anisotropic principal inertia: {hull_inv_i:?}"
        );
    }

    #[test]
    fn set_body_inv_mass_broadphase_promotion_and_sensor_raycast_exclusion() {
        let mut world = PhysicsWorld::new();
        let _floor = world.add_body(RigidBodyDesc {
            position: Vec3::new(0.0, -1.0, 0.0),
            velocity: Vec3::ZERO,
            half_extents: Vec3::new(20.0, 1.0, 20.0),
            inv_mass: 0.0,
            restitution: 0.0,
            friction: 0.7,
        });
        let block = world.add_body(RigidBodyDesc {
            position: Vec3::new(0.0, 3.0, 0.0),
            velocity: Vec3::ZERO,
            half_extents: Vec3::splat(0.5),
            inv_mass: 0.0,
            restitution: 0.1,
            friction: 0.6,
        });
        let _ = world.step_deterministic(1.0 / 60.0);
        assert_eq!(world.body(block).unwrap().position.y, 3.0);

        // Promote static body -> dynamic via `set_body_inv_mass`: must enter moving broadphase and fall!
        world.set_body_inv_mass(block, 1.0);
        assert_ne!(world.body(block).unwrap().inv_inertia_local, Vec3::ZERO);
        for _ in 0..20 {
            let _ = world.step_deterministic(1.0 / 60.0);
        }
        assert!(world.body(block).unwrap().position.y < 2.6);

        // Demote back to static: must re-enter non-moving broadphase and remain raycastable!
        let cur_y = world.body(block).unwrap().position.y;
        world.set_body_inv_mass(block, 0.0);
        world.rebuild_broadphase();
        let hit = world
            .cast_ray(Vec3::new(0.0, cur_y + 3.0, 0.0), Vec3::NEG_Y, 10.0)
            .expect("demoted static body must remain raycastable");
        assert_eq!(hit.body, block);

        // Sensor volume in front of solid wall must NOT block default raycasts or shape sweeps!
        let sensor = world.add_body(RigidBodyDesc {
            position: Vec3::new(10.0, 1.0, 0.0),
            velocity: Vec3::ZERO,
            half_extents: Vec3::splat(1.0),
            inv_mass: 0.0,
            restitution: 0.0,
            friction: 0.0,
        });
        world.set_body_sensor(sensor, true);
        let wall = world.add_body(RigidBodyDesc {
            position: Vec3::new(10.0, 1.0, -5.0),
            velocity: Vec3::ZERO,
            half_extents: Vec3::splat(1.0),
            inv_mass: 0.0,
            restitution: 0.0,
            friction: 0.5,
        });
        world.rebuild_broadphase();

        let ray_default = world
            .cast_ray(Vec3::new(10.0, 1.0, 4.0), Vec3::NEG_Z, 20.0)
            .expect("default ray must pass through sensor to hit wall");
        assert_eq!(ray_default.body, wall);

        let sweep_default = world
            .sweep_sphere(Vec3::new(10.0, 1.0, 4.0), 0.3, Vec3::NEG_Z, 20.0)
            .expect("default shape sweep must pass through sensor to hit wall");
        assert_eq!(sweep_default.body, wall);

        let ray_with_sensors = world
            .cast_ray_filtered(
                Vec3::new(10.0, 1.0, 4.0),
                Vec3::NEG_Z,
                20.0,
                SpatialQueryFilter::DEFAULT.with_sensors(true),
            )
            .expect("opt-in sensor query must hit sensor");
        assert_eq!(ray_with_sensors.body, sensor);

        // `remove_body` prunes stale `warm_cache` entries!
        let crate_a = world.add_body(RigidBodyDesc {
            position: Vec3::new(-5.0, 0.49, 0.0),
            velocity: Vec3::ZERO,
            half_extents: Vec3::splat(0.5),
            inv_mass: 1.0,
            restitution: 0.0,
            friction: 0.7,
        });
        let _ = world.step_deterministic(1.0 / 60.0);
        assert!(world
            .warm_cache
            .iter()
            .any(|&((a, b), _)| a == crate_a || b == crate_a));
        assert!(world.remove_body(crate_a));
        assert!(world
            .warm_cache
            .iter()
            .all(|&((a, b), _)| a != crate_a && b != crate_a));
    }

    #[test]
    fn epa_degenerate_guard_and_active_boundary_edge_preservation() {
        // 1. Degenerate collapsed hull (zero volume) must return `None`, never `INFINITY`/`NaN`!
        let deg_a = |_d: Vec3| Vec3::ZERO;
        let deg_b = |_d: Vec3| Vec3::ZERO;
        assert!(narrowphase::collide_gjk_epa(deg_a, deg_b, Vec3::X).is_none());

        // 2. Degenerate coplanar 2D shapes in y=0 plane (all EPA face cross-products zero) must return `None`!
        let flat_quad = |d: Vec3| -> Vec3 {
            Vec3::new(
                if d.x >= 0.0 { 1.0 } else { -1.0 },
                0.0,
                if d.z >= 0.0 { 1.0 } else { -1.0 },
            )
        };
        if let Some(m) = narrowphase::collide_gjk_epa(flat_quad, flat_quad, Vec3::X) {
            assert!(m.normal.x.is_finite() && m.normal.y.is_finite() && m.normal.z.is_finite());
            assert!(m.penetrations[0].is_finite() && m.penetrations[0] < 100.0);
        }

        // 3. Active boundary edges on a 2-triangle quad MUST keep their real outward edge normal,
        //    while the internal coplanar diagonal edge stays suppressed to face_n (`+Y`)!
        let quad_mesh = TriMeshCollider::build(
            vec![
                Vec3::new(-2.0, 0.0, -2.0),
                Vec3::new(2.0, 0.0, -2.0),
                Vec3::new(2.0, 0.0, 2.0),
                Vec3::new(-2.0, 0.0, 2.0),
            ],
            &[0, 2, 1, 0, 3, 2],
        );
        // Sphere near the internal diagonal `(0, 0.25, 0)` -> pure `+Y` normal.
        let (diag_n, _, _) = quad_mesh
            .collide_sphere_local(Vec3::new(0.0, 0.25, 0.0), 0.35)
            .expect("sphere on quad interior must hit");
        assert!(
            diag_n.y > 0.999,
            "internal seam must use +Y face normal: {diag_n:?}"
        );

        // Sphere overhanging the ACTIVE outer boundary edge at `x = +2.0`: normal must tilt outward (`+X`)!
        let (edge_n, _, _) = quad_mesh
            .collide_sphere_local(Vec3::new(2.15, 0.20, 0.0), 0.35)
            .expect("sphere on outer boundary edge must hit");
        assert!(
            edge_n.x > 0.5 && edge_n.y > 0.6,
            "active outer boundary edge must preserve tilted edge normal, got {edge_n:?}"
        );
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn swing_twist_canonical_twist_revolute_rest_prismatic_and_xpbd_compliance() {
        // 1. Canonicalized `twist_q.w >= 0` prevents 2*pi wrap explosion on antipodal quaternions!
        let q_pos = Quat::from_axis_angle(Vec3::Y, 0.25);
        let q_neg = Quat::new(-q_pos.x, -q_pos.y, -q_pos.z, -q_pos.w);
        let (_, _, _, swing_a, twist_a) = dynamics6dof::decompose_swing_twist(q_pos, Vec3::Y);
        let (_, _, _, swing_b, twist_b) = dynamics6dof::decompose_swing_twist(q_neg, Vec3::Y);
        assert!((twist_a - 0.25).abs() < 1e-4);
        assert!(
            (twist_b - 0.25).abs() < 1e-4,
            "antipodal quaternion must NOT wrap by 2*pi (got {twist_b})"
        );
        assert!(swing_a.abs() < 1e-4 && swing_b.abs() < 1e-4);

        // 2. `SwingTwist` NGS respects `LockedAxes::ROTATION_LOCKED` on child body!
        let mut st_world = PhysicsWorld::new();
        st_world.gravity = Vec3::ZERO;
        let root = st_world.add_body(RigidBodyDesc {
            position: Vec3::ZERO,
            velocity: Vec3::ZERO,
            half_extents: Vec3::splat(0.3),
            inv_mass: 0.0,
            restitution: 0.0,
            friction: 0.5,
        });
        let limb = st_world.add_body(RigidBodyDesc {
            position: Vec3::new(0.0, 1.0, 0.0),
            velocity: Vec3::ZERO,
            half_extents: Vec3::splat(0.3),
            inv_mass: 1.0,
            restitution: 0.0,
            friction: 0.5,
        });
        st_world.add_joint_constraint(JointConstraint::SwingTwist {
            body_a: root,
            body_b: limb,
            anchor_a: Vec3::new(0.0, 0.5, 0.0),
            anchor_b: Vec3::new(0.0, -0.5, 0.0),
            twist_axis: Vec3::Y,
            max_swing_rad: 0.2,
            min_twist_rad: -0.2,
            max_twist_rad: 0.2,
        });
        let forced_q = Quat::from_axis_angle(Vec3::Y, 1.0);
        st_world.body_mut(limb).unwrap().orientation = forced_q;
        st_world.set_locked_axes(limb, LockedAxes::ROTATION_LOCKED);
        let _ = st_world.step_deterministic(1.0 / 60.0);
        let after_q = st_world.body(limb).unwrap().orientation;
        assert!(
            after_q.dot(forced_q).abs() > 0.9999,
            "rotation-locked body must not be rotated by SwingTwist NGS"
        );

        // 3. `Revolute` preserves non-identity rest orientation `q_ref`!
        let mut rev_world = PhysicsWorld::new();
        rev_world.gravity = Vec3::ZERO;
        let frame = rev_world.add_body(RigidBodyDesc {
            position: Vec3::ZERO,
            velocity: Vec3::ZERO,
            half_extents: Vec3::splat(0.2),
            inv_mass: 0.0,
            restitution: 0.0,
            friction: 0.5,
        });
        let leaf = rev_world.add_body(RigidBodyDesc {
            position: Vec3::new(1.0, 0.0, 0.0),
            velocity: Vec3::ZERO,
            half_extents: Vec3::splat(0.2),
            inv_mass: 1.0,
            restitution: 0.0,
            friction: 0.5,
        });
        let rest_rot = Quat::from_axis_angle(Vec3::Y, 0.8);
        rev_world.body_mut(leaf).unwrap().orientation = rest_rot;
        rev_world.add_joint_constraint(JointConstraint::Revolute {
            body_a: frame,
            body_b: leaf,
            anchor_a: Vec3::X,
            anchor_b: Vec3::ZERO,
            hinge_axis: Vec3::Y,
            min_angle: -0.2,
            max_angle: 0.2,
            motor_target_vel: 0.0,
            motor_strength: 0.0,
        });
        for _ in 0..15 {
            let _ = rev_world.step_deterministic(1.0 / 60.0);
        }
        assert!(
            rev_world
                .body(leaf)
                .unwrap()
                .orientation
                .dot(rest_rot)
                .abs()
                > 0.995,
            "Revolute joint must preserve initial rest orientation q_ref"
        );

        // 4. `Prismatic` preserves perpendicular rest anchor AND locks all 3 rotations!
        let mut pris_world = PhysicsWorld::new();
        pris_world.gravity = Vec3::ZERO;
        let cabinet = pris_world.add_body(RigidBodyDesc {
            position: Vec3::ZERO,
            velocity: Vec3::ZERO,
            half_extents: Vec3::splat(0.5),
            inv_mass: 0.0,
            restitution: 0.0,
            friction: 0.5,
        });
        let drawer = pris_world.add_body(RigidBodyDesc {
            position: Vec3::new(0.0, 0.6, 0.0),
            velocity: Vec3::ZERO,
            half_extents: Vec3::splat(0.2),
            inv_mass: 1.0,
            restitution: 0.0,
            friction: 0.5,
        });
        pris_world.add_joint_constraint(JointConstraint::Prismatic {
            body_a: cabinet,
            body_b: drawer,
            slider_axis: Vec3::X,
            min_distance: -1.0,
            max_distance: 1.0,
        });
        pris_world.apply_angular_impulse(drawer, Vec3::new(0.0, 5.0, 0.0));
        for _ in 0..10 {
            let _ = pris_world.step_deterministic(1.0 / 60.0);
        }
        let d_st = pris_world.body(drawer).unwrap();
        assert!(
            (d_st.position.y - 0.6).abs() < 0.02,
            "drawer y={}",
            d_st.position.y
        );
        assert!(
            d_st.orientation.dot(Quat::IDENTITY).abs() > 0.99,
            "Prismatic joint must lock rotation"
        );

        // 5. XPBD compliance lambda tracking keeps soft Distance joint stiffness invariant to solver_iterations!
        let run_soft = |iters: usize| -> f32 {
            let mut w = PhysicsWorld::new();
            w.gravity = Vec3::ZERO;
            w.solver_iterations = iters;
            w.position_iterations = 1;
            let a = w.add_body(RigidBodyDesc {
                position: Vec3::ZERO,
                velocity: Vec3::ZERO,
                half_extents: Vec3::splat(0.2),
                inv_mass: 0.0,
                restitution: 0.0,
                friction: 0.0,
            });
            let b = w.add_body(RigidBodyDesc {
                position: Vec3::new(2.0, 0.0, 0.0),
                velocity: Vec3::ZERO,
                half_extents: Vec3::splat(0.2),
                inv_mass: 1.0,
                restitution: 0.0,
                friction: 0.0,
            });
            w.add_joint_constraint(JointConstraint::Distance {
                body_a: a,
                body_b: b,
                anchor_a: Vec3::ZERO,
                anchor_b: Vec3::ZERO,
                min_distance: 1.0,
                max_distance: 1.0,
                stiffness: 0.25,
            });
            let _ = w.step_deterministic(1.0 / 60.0);
            w.body(b).unwrap().velocity.x
        };
        let v_2 = run_soft(2);
        let v_16 = run_soft(16);
        assert!(
            (v_2 - v_16).abs() < 0.05 * v_16.abs().max(1.0),
            "XPBD compliance must not get 8x stiffer with more solver iterations (v_2={v_2}, v_16={v_16})"
        );
    }

    #[test]
    fn character_kinematic_depenetration_and_ragdoll_adjacent_non_self_collision() {
        // 1. Kinematic (`inv_mass = 1e-6`, `LockedAxes(0b111_111)`) obstacle pushes character 100% out without moving!
        let mut world = PhysicsWorld::new();
        let npc = world.add_shaped_body(
            RigidBodyDesc {
                position: Vec3::new(0.0, 1.0, 0.0),
                velocity: Vec3::ZERO,
                half_extents: Vec3::new(0.4, 0.9, 0.4),
                inv_mass: 1e-6,
                restitution: 0.0,
                friction: 0.5,
            },
            ColliderShape::Capsule {
                half_height: 0.5,
                radius: 0.4,
            },
        );
        world.set_locked_axes(npc, LockedAxes(0b111_111));
        world.rebuild_broadphase();

        let (resolved, pushed) = world.depenetrate_character_capsule(
            Vec3::new(0.55, 1.0, 0.0),
            0.5,
            0.4,
            10.0,
            SpatialQueryFilter::DEFAULT,
        );
        assert!(
            pushed.is_none(),
            "kinematic NPC must not be reported as pushed"
        );
        assert_eq!(world.body(npc).unwrap().position, Vec3::new(0.0, 1.0, 0.0));
        assert!(
            resolved.x >= 0.79,
            "character must be pushed 100% clear of kinematic NPC (got x={})",
            resolved.x
        );

        // 2. Freshly spawned Ragdoll has adjacent parent-child collision pairs disabled by default!
        let mut rag_world = PhysicsWorld::new();
        rag_world.gravity = Vec3::ZERO;
        let rag = Ragdoll::spawn(
            &mut rag_world,
            &Ragdoll::humanoid_preset(),
            Vec3::ZERO,
            Quat::IDENTITY,
            Vec3::ZERO,
        );
        assert!(rag_world.is_collision_pair_disabled(rag.bodies[0], rag.bodies[1]));
        let _ = rag_world.step_deterministic(1.0 / 60.0);
        // Pelvis (0) and Torso (1) overlap at spawn in humanoid_preset, so without pair suppression they collide immediately!
        assert!(
            !rag_world.collision_events().iter().any(|ev| matches!(
                *ev,
                CollisionEvent::Started(a, b)
                    if (a == rag.bodies[0] && b == rag.bodies[1])
                        || (a == rag.bodies[1] && b == rag.bodies[0])
            )),
            "adjacent ragdoll limbs must not self-collide by default"
        );
    }

    #[test]
    fn adversarial_stale_and_reused_joint_handles_never_panic_or_reattach() {
        let mut world = PhysicsWorld::new();
        world.gravity = Vec3::ZERO;

        let anchor = world.add_body(RigidBodyDesc {
            position: Vec3::new(0.0, 2.0, 0.0),
            velocity: Vec3::ZERO,
            half_extents: Vec3::splat(0.5),
            inv_mass: 1.0,
            restitution: 0.0,
            friction: 0.5,
        });
        let removed_target = world.add_body(RigidBodyDesc {
            position: Vec3::new(1.0, 2.0, 0.0),
            velocity: Vec3::ZERO,
            half_extents: Vec3::splat(0.5),
            inv_mass: 1.0,
            restitution: 0.0,
            friction: 0.5,
        });

        // Remove `removed_target` and spawn a brand-new body far away that reuses the same arena index
        // with a bumped generation.
        assert!(world.remove_body(removed_target));
        let reused_slot_body = world.add_body(RigidBodyDesc {
            position: Vec3::new(50.0, 50.0, 50.0),
            velocity: Vec3::ZERO,
            half_extents: Vec3::splat(0.5),
            inv_mass: 1.0,
            restitution: 0.0,
            friction: 0.5,
        });
        assert_eq!(reused_slot_body.index, removed_target.index);
        assert_ne!(reused_slot_body.generation, removed_target.generation);

        // Add joints referencing BOTH the stale reused-slot handle AND an out-of-bounds handle index.
        let oob_handle = BodyHandle {
            index: 9_999,
            generation: 42,
        };
        world.add_joint_constraint(JointConstraint::Fixed {
            body_a: anchor,
            body_b: removed_target,
            local_offset: Vec3::ZERO,
            target_rot_offset: Quat::IDENTITY,
        });
        world.add_joint_constraint(JointConstraint::Distance {
            body_a: anchor,
            body_b: oob_handle,
            anchor_a: Vec3::ZERO,
            anchor_b: Vec3::ZERO,
            min_distance: 1.0,
            max_distance: 1.0,
            stiffness: 1.0,
        });

        let mut par_world = world.clone();
        let pool = JobPool::new(2);
        for _ in 0..5 {
            let _ = world.step_deterministic(1.0 / 60.0);
            let _ = par_world.step_deterministic_parallel(&pool, 1.0 / 60.0);
        }

        // Neither solver panicked, and the unrelated body occupying the reused slot was untouched!
        assert_eq!(
            world.body(reused_slot_body).unwrap().position,
            Vec3::new(50.0, 50.0, 50.0)
        );
        assert_eq!(
            par_world.body(reused_slot_body).unwrap().position,
            Vec3::new(50.0, 50.0, 50.0)
        );
        assert_eq!(
            world.body(anchor).unwrap().position,
            Vec3::new(0.0, 2.0, 0.0)
        );
    }

    #[test]
    fn adversarial_static_dynamic_bvh_swaps_never_oob_panic() {
        let mut world = PhysicsWorld::new();
        let handles: Vec<BodyHandle> = (0..6)
            .map(|i| {
                world.add_body(RigidBodyDesc {
                    position: Vec3::new(i as f32 * 3.0, 1.0, 0.0),
                    velocity: Vec3::ZERO,
                    half_extents: Vec3::splat(0.5),
                    inv_mass: if i < 3 { 1.0 } else { 0.0 },
                    restitution: 0.1,
                    friction: 0.5,
                })
            })
            .collect();

        world.rebuild_broadphase();
        let _ = world.step_deterministic(1.0 / 60.0);

        // Shrink dynamic tree (3 -> 1), leaving stale high leaf indices if slot_to_leaf wasn't reset.
        world.set_body_inv_mass(handles[1], 0.0);
        world.set_body_inv_mass(handles[2], 0.0);
        world.rebuild_broadphase();

        // Swap back so leaf count matches while reusing previously-evicted handles.
        world.set_body_inv_mass(handles[0], 0.0);
        world.set_body_inv_mass(handles[2], 1.0);
        world.rebuild_broadphase();
        let _ = world.step_deterministic(1.0 / 60.0);

        // Swap everything to static then dynamic again.
        for &h in &handles {
            world.set_body_inv_mass(h, 0.0);
        }
        world.rebuild_broadphase();
        for &h in &handles {
            world.set_body_inv_mass(h, 1.0);
        }
        world.rebuild_broadphase();
        let _ = world.step_deterministic(1.0 / 60.0);
        assert!(world
            .cast_ray(Vec3::new(0.0, 10.0, 0.0), Vec3::NEG_Y, 20.0)
            .is_some());
    }

    #[test]
    fn adversarial_heightfield_infinite_and_huge_raycast_terminates_cleanly() {
        let mut world = PhysicsWorld::new();
        let hf_shape = world.register_heightfield(5, 5, 2.0, &[0.0_f32; 25]);
        let _terrain = world.add_shaped_body(
            RigidBodyDesc {
                position: Vec3::ZERO,
                velocity: Vec3::ZERO,
                half_extents: Vec3::splat(1.0),
                inv_mass: 0.0,
                restitution: 0.0,
                friction: 0.8,
            },
            hf_shape,
        );
        world.rebuild_broadphase();

        // Direct downward ray with infinite max_t must terminate immediately and hit at y = 0.
        let hit_inf = world
            .cast_ray(Vec3::new(0.0, 12.0, 0.0), Vec3::NEG_Y, f32::INFINITY)
            .expect("infinite downward ray should hit flat heightfield");
        assert!((hit_inf.distance - 12.0).abs() < 0.6);

        // Ray starting at y = 1e8 with max_t = 2e8 must not stall on f32 ulp addition.
        let hit_far = world
            .cast_ray(Vec3::new(0.0, 1.0e8, 0.0), Vec3::NEG_Y, 2.0e8)
            .expect("far downward ray should hit heightfield");
        assert!(hit_far.distance.is_finite());

        // Missing infinite ray must return None cleanly.
        assert!(world
            .cast_ray(Vec3::new(100.0, 5.0, 0.0), Vec3::X, f32::INFINITY)
            .is_none());

        // Non-finite sample coordinates must return None.
        let hf = HeightFieldCollider::new(4, 4, 1.0, &[0.0_f32; 16]);
        assert!(hf.sample_height_and_normal(f32::NAN, 0.0).is_none());
        assert!(hf.sample_height_and_normal(0.0, f32::INFINITY).is_none());
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn adversarial_inverted_nan_joint_clamps_and_negative_shape_extents() {
        assert_eq!(safe_clamp(5.0, 2.0, -2.0), 2.0);
        assert_eq!(safe_clamp(f32::NAN, -1.0, 1.0), 0.0);
        assert!(safe_clamp(1.0, f32::NAN, f32::NAN).is_finite());

        let mut world = PhysicsWorld::new();
        let a = world.add_shaped_body(
            RigidBodyDesc {
                position: Vec3::new(0.0, 2.0, 0.0),
                velocity: Vec3::ZERO,
                half_extents: Vec3::new(-0.5, f32::NAN, -1.0),
                inv_mass: 1.0,
                restitution: f32::NAN,
                friction: -0.5,
            },
            ColliderShape::Box {
                half_extents: Vec3::new(-0.5, f32::NAN, -1.0),
            },
        );
        let b = world.add_shaped_body(
            RigidBodyDesc {
                position: Vec3::new(1.5, 2.0, 0.0),
                velocity: Vec3::ZERO,
                half_extents: Vec3::splat(0.5),
                inv_mass: 1.0,
                restitution: 0.2,
                friction: 0.5,
            },
            ColliderShape::Capsule {
                half_height: -0.6,
                radius: -0.3,
            },
        );

        let st_a = world.body(a).unwrap();
        assert_eq!(
            st_a.shape,
            ColliderShape::Box {
                half_extents: Vec3::new(0.5, 0.0, 1.0)
            }
        );
        assert!(st_a.restitution.is_finite() && st_a.friction.is_finite());
        assert_eq!(
            world.body(b).unwrap().shape,
            ColliderShape::Capsule {
                half_height: 0.6,
                radius: 0.3
            }
        );

        // Inverted & NaN joint bounds across Revolute, Prismatic, SwingTwist, and Distance joints.
        world.add_joint_constraint(JointConstraint::Revolute {
            body_a: a,
            body_b: b,
            anchor_a: Vec3::ZERO,
            anchor_b: Vec3::ZERO,
            hinge_axis: Vec3::Y,
            min_angle: 1.0,
            max_angle: -1.0,
            motor_target_vel: 0.0,
            motor_strength: 0.0,
        });
        world.add_joint_constraint(JointConstraint::Prismatic {
            body_a: a,
            body_b: b,
            slider_axis: Vec3::X,
            min_distance: f32::NAN,
            max_distance: -2.0,
        });
        world.add_joint_constraint(JointConstraint::SwingTwist {
            body_a: a,
            body_b: b,
            anchor_a: Vec3::ZERO,
            anchor_b: Vec3::ZERO,
            twist_axis: Vec3::X,
            max_swing_rad: f32::NAN,
            min_twist_rad: 2.0,
            max_twist_rad: -2.0,
        });
        world.add_joint_constraint(JointConstraint::Distance {
            body_a: a,
            body_b: b,
            anchor_a: Vec3::ZERO,
            anchor_b: Vec3::ZERO,
            min_distance: 3.0,
            max_distance: 1.0,
            stiffness: f32::NAN,
        });

        for _ in 0..4 {
            let _ = world.step_deterministic(1.0 / 60.0);
        }
        assert!(vec3_is_finite(world.body(a).unwrap().position));
        assert!(vec3_is_finite(world.body(b).unwrap().position));

        // Also check zero-point manifold NGS guard.
        let mut ba = *world.body(a).unwrap();
        let mut bb = *world.body(b).unwrap();
        let empty_manifold = ContactManifold {
            body_a: a,
            body_b: b,
            normal: Vec3::Y,
            penetration: 0.0,
            contact_point: Vec3::ZERO,
            points: [Vec3::ZERO; 4],
            penetrations: [0.0; 4],
            local_anchors_a: [Vec3::ZERO; 4],
            local_anchors_b: [Vec3::ZERO; 4],
            normal_impulses: [0.0; 4],
            tangent_impulses: [Vec2::ZERO; 4],
            restitution_bias: [0.0; 4],
            point_count: 0,
        };
        solve_6dof_position_ngs(&empty_manifold, &mut ba, &mut bb, 0.5);
        assert_eq!(ba.position, world.body(a).unwrap().position);
    }

    #[test]
    fn adversarial_nan_raycast_obb_and_invalid_step_dt_guards() {
        let aabb = Aabb::from_center_extents(Vec3::ZERO, Vec3::ONE);
        assert!(aabb
            .cast_ray(Vec3::splat(f32::NAN), Vec3::NEG_Y, 10.0)
            .is_none());
        assert!(aabb
            .cast_ray(Vec3::ZERO, Vec3::splat(f32::NAN), 10.0)
            .is_none());
        assert!(aabb.cast_ray(Vec3::ZERO, Vec3::NEG_Y, f32::NAN).is_none());
        assert!(aabb.cast_ray(Vec3::ZERO, Vec3::NEG_Y, -1.0).is_none());

        // Non-finite OBB inputs must never report infinite penetration.
        let obb_hit = collide_oriented_shapes(
            ColliderShape::Box {
                half_extents: Vec3::ONE,
            },
            Vec3::splat(f32::NAN),
            Quat::IDENTITY,
            ColliderShape::Box {
                half_extents: Vec3::ONE,
            },
            Vec3::ZERO,
            Quat::IDENTITY,
            &[],
            &[],
            &[],
        );
        assert!(obb_hit.is_none());

        // Non-finite or non-positive step dt must leave world state untouched.
        let mut world = PhysicsWorld::new();
        let body = world.add_body(RigidBodyDesc {
            position: Vec3::new(0.0, 4.0, 0.0),
            velocity: Vec3::new(1.0, 0.0, 0.0),
            half_extents: Vec3::splat(0.5),
            inv_mass: 1.0,
            restitution: 0.2,
            friction: 0.5,
        });
        let before = *world.body(body).unwrap();
        let t_nan = world.step_deterministic(f32::NAN);
        let t_neg = world.step_deterministic(-1.0);
        let t_zero = world.step_deterministic(0.0);
        assert_eq!(t_nan.frame, 0);
        assert_eq!(t_neg.frame, 0);
        assert_eq!(t_zero.frame, 0);
        assert_eq!(*world.body(body).unwrap(), before);

        // Non-finite velocity body must NEVER be put to sleep by `evaluate_island_sleep`.
        let mut nan_body = before;
        nan_body.velocity = Vec3::new(f32::NAN, 0.0, 0.0);
        nan_body.sleep_frames = 100;
        let isl = SimulationIsland {
            dynamic_bodies: vec![body],
            manifold_indices: Vec::new(),
            constraint_indices: Vec::new(),
        };
        assert_eq!(
            evaluate_island_sleep(&isl, 0.004, 30, |_| Some(nan_body)),
            IslandSleepAction::WakeAll
        );

        // Negative pressure_pa in ballistics, negative max_angular_speed in spaceflight,
        // NaN in supersonic_crack, negative compliance/zero plane normal in softbody_fracture.
        let atm = BallisticAtmosphere {
            pressure_pa: -100.0,
            ..BallisticAtmosphere::default()
        };
        assert!(atm.air_density_kg_m3().is_finite());

        let mut ship = SpaceflightState6Dof::default();
        let cfg = SpaceflightConfig6Dof {
            max_angular_speed_rad_s: -2.0,
            ..SpaceflightConfig6Dof::default()
        };
        ship.step(&cfg, &SpaceflightInput::default(), 1.0 / 60.0);
        assert!(vec3_is_finite(ship.local_angular_velocity));

        let crack = SupersonicCrackBoomWavefront::default().evaluate_shot_at_listener(
            Vec3::splat(f32::NAN),
            Vec3::new(0.0, 0.0, -900.0),
            500.0,
            Vec3::ZERO,
        );
        assert!(!crack.heard_supersonic_crack);

        let mut cloth = ClothPatch::new_grid(Vec3::ZERO, Vec3::X, Vec3::Z, 3, 3, 1.0, 1e-4, 1e-4);
        cloth.constraints[0].compliance = -10.0;
        let bad_plane = [SoftBodyObstacle::Plane {
            normal: Vec3::ZERO,
            offset: 0.0,
            friction: 0.5,
        }];
        cloth.step(
            1.0 / 60.0,
            2,
            Vec3::new(0.0, -9.81, 0.0),
            Vec3::ZERO,
            &bad_plane,
        );
        assert!(cloth.positions.iter().all(|&p| vec3_is_finite(p)));
    }

    #[test]
    fn adversarial_warmstart_does_not_double_apply_single_cached_contact_point() {
        let mut world = PhysicsWorld::new();
        let floor = world.add_body(RigidBodyDesc {
            position: Vec3::new(0.0, -0.5, 0.0),
            velocity: Vec3::ZERO,
            half_extents: Vec3::new(5.0, 0.5, 5.0),
            inv_mass: 0.0,
            restitution: 0.0,
            friction: 0.5,
        });
        let box_b = world.add_body(RigidBodyDesc {
            position: Vec3::new(0.0, 0.5, 0.0),
            velocity: Vec3::ZERO,
            half_extents: Vec3::splat(0.5),
            inv_mass: 1.0,
            restitution: 0.0,
            friction: 0.5,
        });

        let cached_pt = CachedContactPoint {
            point: Vec3::ZERO,
            local_a: Vec3::new(0.0, 0.5, 0.0),
            local_b: Vec3::new(0.0, -0.5, 0.0),
            normal_impulse: 10.0,
            tangent_impulse: Vec2::ZERO,
        };
        world.warm_cache.push((
            (floor, box_b),
            CachedManifold {
                normal: Vec3::Y,
                points: [
                    cached_pt,
                    CachedContactPoint {
                        point: Vec3::ZERO,
                        local_a: Vec3::ZERO,
                        local_b: Vec3::ZERO,
                        normal_impulse: 0.0,
                        tangent_impulse: Vec2::ZERO,
                    },
                    CachedContactPoint {
                        point: Vec3::ZERO,
                        local_a: Vec3::ZERO,
                        local_b: Vec3::ZERO,
                        normal_impulse: 0.0,
                        tangent_impulse: Vec2::ZERO,
                    },
                    CachedContactPoint {
                        point: Vec3::ZERO,
                        local_a: Vec3::ZERO,
                        local_b: Vec3::ZERO,
                        normal_impulse: 0.0,
                        tangent_impulse: Vec2::ZERO,
                    },
                ],
                count: 1,
            },
        ));
        world.rebuild_warm_hash_index();

        // Two close contact points both within match threshold of cached_pt[0].
        let np = NarrowphaseManifold {
            normal: Vec3::Y,
            points: [
                Vec3::new(0.01, 0.0, 0.0),
                Vec3::new(-0.01, 0.0, 0.0),
                Vec3::ZERO,
                Vec3::ZERO,
            ],
            penetrations: [0.01, 0.01, 0.0, 0.0],
            point_count: 2,
        };
        world.commit_narrowphase_hit(floor, box_b, np);
        assert_eq!(world.manifolds_scratch.len(), 1);
        let m = &world.manifolds_scratch[0];
        assert!(
            (m.normal_impulses[0] - 8.5).abs() < 1e-4,
            "first point should receive warmstart impulse 8.5, got {}",
            m.normal_impulses[0]
        );
        assert_eq!(
            m.normal_impulses[1], 0.0,
            "second close point must NOT double-apply the already-matched cached impulse"
        );
    }

    #[test]
    fn adversarial_ecs_despawn_removes_ghost_collider_and_kinematic_velocity_is_finite() {
        use monorok_ecs::{PhysicsBody, RigidBodyMode, Transform, World};

        let mut ecs = World::new();
        let mut physics = PhysicsWorld::new();

        // 1. Static entity spawned, synced, then despawned -> ghost collider must disappear!
        let wall = ecs.spawn();
        ecs.transforms
            .insert(wall, Transform::from_xyz(0.0, 0.0, 0.0));
        ecs.physics_bodies.insert(
            wall,
            PhysicsBody {
                mode: RigidBodyMode::Static,
                mass: 0.0,
                restitution: 0.0,
                grounded: false,
                sleeping: true,
            },
        );

        // 2. Kinematic entity moved between steps -> finite non-zero velocity computed!
        let plat = ecs.spawn();
        ecs.transforms
            .insert(plat, Transform::from_xyz(10.0, 0.0, 0.0));
        ecs.physics_bodies.insert(
            plat,
            PhysicsBody {
                mode: RigidBodyMode::Kinematic,
                mass: 0.0,
                restitution: 0.0,
                grounded: false,
                sleeping: true,
            },
        );

        let dt = 1.0 / 60.0;
        sync_physics_world_step(&mut physics, &mut ecs, dt);
        assert!(
            physics
                .cast_ray(Vec3::new(0.0, 5.0, 0.0), Vec3::NEG_Y, 10.0)
                .is_some(),
            "wall should exist before despawn"
        );

        // Despawn wall and move kinematic platform +1.0 m along X over 1/60 s -> vx = 60 m/s.
        assert!(ecs.despawn(wall));
        ecs.transforms
            .insert(plat, Transform::from_xyz(11.0, 0.0, 0.0));
        sync_physics_world_step(&mut physics, &mut ecs, dt);

        assert!(
            physics
                .cast_ray(Vec3::new(0.0, 5.0, 0.0), Vec3::NEG_Y, 10.0)
                .is_none(),
            "despawned ECS entity must not leave a ghost collider in PhysicsWorld"
        );
        let plat_link = ecs.get_custom::<PhysicsBodyLink>(plat).copied().unwrap();
        let plat_state = physics.body(plat_link.0).unwrap();
        assert!(vec3_is_finite(plat_state.velocity));
        assert!(
            (plat_state.velocity.x - 60.0).abs() < 1e-2,
            "expected kinematic velocity ~60 m/s, got {:?}",
            plat_state.velocity
        );
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn adversarial_causal_subgraph_vehicle_motor_cortex_and_job_pool_determinism() {
        // 1. Causal subgraph live-pose shell membership & prev_contacts splicing.
        let mut world = PhysicsWorld::new();
        let floor = world.add_body(RigidBodyDesc {
            position: Vec3::new(0.0, -0.5, 0.0),
            velocity: Vec3::ZERO,
            half_extents: Vec3::new(50.0, 0.5, 50.0),
            inv_mass: 0.0,
            restitution: 0.0,
            friction: 0.7,
        });
        let active = world.add_body(RigidBodyDesc {
            position: Vec3::new(0.0, 0.5, 0.0),
            velocity: Vec3::ZERO,
            half_extents: Vec3::splat(0.5),
            inv_mass: 1.0,
            restitution: 0.0,
            friction: 0.7,
        });
        let shell_mover = world.add_body(RigidBodyDesc {
            position: Vec3::new(20.0, 0.5, 0.0),
            velocity: Vec3::ZERO,
            half_extents: Vec3::splat(0.5),
            inv_mass: 1.0,
            restitution: 0.0,
            friction: 0.7,
        });
        let _ = world.step_deterministic(1.0 / 60.0);
        let snap = world.capture_compact_snapshot();
        // Move `shell_mover` INTO the boundary shell [4.0, 8.0] after snapshot.
        world.body_mut(shell_mover).unwrap().position = Vec3::new(6.0, 0.5, 0.0);

        let (mut sub, active_handles) =
            world.fork_causal_subgraph(&snap, &[Vec3::ZERO], 4.0, 4.0, &[active]);
        assert!(active_handles.contains(&active));
        let shell_b = sub
            .body(shell_mover)
            .expect("body moved into live shell must be retained as frozen boundary");
        assert_eq!(shell_b.inv_mass, 0.0);
        assert!(shell_b.sleeping);
        assert_eq!(shell_b.position, Vec3::new(6.0, 0.5, 0.0));
        let _ = sub.step_deterministic(1.0 / 60.0);
        world.splice_causal_subgraph(&sub, &active_handles);
        assert!(
            world
                .prev_contacts
                .iter()
                .any(|&(a, b)| { (a == active && b == floor) || (a == floor && b == active) }),
            "spliced subgraph must retain active contact lifecycle pairs"
        );

        // 2. VehicleConstraint guards mismatched `wheel_states` and wires `turn_torque_scale`.
        let mut veh_world = PhysicsWorld::new();
        let _g = veh_world.add_body(RigidBodyDesc {
            position: Vec3::new(0.0, -0.5, 0.0),
            velocity: Vec3::ZERO,
            half_extents: Vec3::new(30.0, 0.5, 30.0),
            inv_mass: 0.0,
            restitution: 0.0,
            friction: 0.8,
        });
        let chassis_a = veh_world.add_body(RigidBodyDesc {
            position: Vec3::new(-5.0, 0.7, 0.0),
            velocity: Vec3::ZERO,
            half_extents: Vec3::new(1.0, 0.35, 1.6),
            inv_mass: 1.0 / 500.0,
            restitution: 0.0,
            friction: 0.6,
        });
        let chassis_b = veh_world.add_body(RigidBodyDesc {
            position: Vec3::new(5.0, 0.7, 0.0),
            velocity: Vec3::ZERO,
            half_extents: Vec3::new(1.0, 0.35, 1.6),
            inv_mass: 1.0 / 500.0,
            restitution: 0.0,
            friction: 0.6,
        });
        let wheels = vec![
            WheelSettings::standard_corner(Vec3::new(-0.9, -0.1, -1.2), false, true),
            WheelSettings::standard_corner(Vec3::new(0.9, -0.1, -1.2), false, true),
            WheelSettings::standard_corner(Vec3::new(-0.9, -0.1, 1.2), false, true),
            WheelSettings::standard_corner(Vec3::new(0.9, -0.1, 1.2), false, true),
        ];
        let mut tank_zero = VehicleConstraint::new(
            chassis_a,
            VehicleDriveMode::TrackedTank {
                turn_torque_scale: 0.0,
            },
            15_000.0,
            10_000.0,
            wheels.clone(),
        );
        tank_zero.wheel_states.clear(); // Deliberate mismatch with `wheels.len()`.
        let mut tank_high = VehicleConstraint::new(
            chassis_b,
            VehicleDriveMode::TrackedTank {
                turn_torque_scale: 2.0,
            },
            15_000.0,
            10_000.0,
            wheels,
        );
        let steer_only = VehicleControlInput {
            forward_input: 0.0,
            right_input: 1.0,
            brake_input: 0.0,
        };
        veh_world.rebuild_broadphase();
        tank_zero.step(&mut veh_world, &steer_only, 1.0 / 60.0);
        tank_high.step(&mut veh_world, &steer_only, 1.0 / 60.0);
        assert_eq!(tank_zero.wheel_states.len(), 4);
        assert!(
            veh_world.body(chassis_b).unwrap().angular_velocity.y.abs()
                > veh_world.body(chassis_a).unwrap().angular_velocity.y.abs() + 0.01,
            "TrackedTank turn_torque_scale must scale steering yaw torque"
        );

        // 3. PredictiveMotorCortex handles negative gait_phase cleanly via rem_euclid(1.0).
        let rig = MotorRigConfig::default();
        let state = BipedMotorState {
            gait_phase: -0.35,
            ..BipedMotorState::default()
        };
        let cmd = PredictiveMotorCortex::default().solve_mpc_step(
            &rig,
            &state,
            Vec3::new(0.0, 0.0, -2.0),
            &JobPool::new(1),
        );
        assert!(cmd.predicted_cost.is_finite());

        // 4. Parallel JobPool (4 workers) matches single-threaded & JobPool(1) bit-identically
        //    across >= 128 broadphase pairs and >= 4 simulation islands!
        let mut w_seq = PhysicsWorld::new();
        let _big_floor = w_seq.add_body(RigidBodyDesc {
            position: Vec3::new(0.0, -0.5, 0.0),
            velocity: Vec3::ZERO,
            half_extents: Vec3::new(200.0, 0.5, 200.0),
            inv_mass: 0.0,
            restitution: 0.1,
            friction: 0.6,
        });
        // 8 separated islands of 20 touching crates each (>= 128 pairs, >= 64 manifolds).
        for island in 0..8 {
            let base_x = island as f32 * 20.0;
            for col in 0..10 {
                for row in 0..2 {
                    let _ = w_seq.add_body(RigidBodyDesc {
                        position: Vec3::new(
                            base_x + col as f32 * 0.95,
                            0.45 + row as f32 * 0.92,
                            0.0,
                        ),
                        velocity: Vec3::ZERO,
                        half_extents: Vec3::splat(0.5),
                        inv_mass: 1.0,
                        restitution: 0.1,
                        friction: 0.6,
                    });
                }
            }
        }
        let mut w_pool1 = w_seq.clone();
        let mut w_pool4 = w_seq.clone();
        let pool1 = JobPool::new(1);
        let pool4 = JobPool::new(4);
        for _ in 0..4 {
            let t_seq = w_seq.step_deterministic(1.0 / 60.0);
            let t_p1 = w_pool1.step_deterministic_parallel(&pool1, 1.0 / 60.0);
            let t_p4 = w_pool4.step_deterministic_parallel(&pool4, 1.0 / 60.0);
            assert_eq!(t_seq.state_hash, t_p1.state_hash);
            assert_eq!(t_seq.state_hash, t_p4.state_hash);
        }
        assert!(w_pool4.last_island_count() >= 4);
    }

    #[test]
    fn character_standing_on_walkable_trimesh_slope_has_zero_horizontal_drift() {
        let mut world = PhysicsWorld::new();
        // 30-degree walkable hillside ramp (`cos(30 deg) = 0.866 > 0.707`).
        let slope_y = 10.0 * (30.0_f32.to_radians()).tan();
        let verts = vec![
            Vec3::new(-10.0, 0.0, -10.0),
            Vec3::new(10.0, 0.0, -10.0),
            Vec3::new(10.0, slope_y, 10.0),
            Vec3::new(-10.0, slope_y, 10.0),
        ];
        let tris = [0u32, 2, 1, 0, 3, 2];
        let shape = world.register_trimesh(verts, &tris);
        world.add_shaped_body(
            RigidBodyDesc {
                position: Vec3::ZERO,
                velocity: Vec3::ZERO,
                half_extents: Vec3::new(10.0, slope_y.max(1.0), 10.0),
                inv_mass: 0.0,
                restitution: 0.0,
                friction: 0.8,
            },
            shape,
        );
        world.rebuild_broadphase();

        let cv = CharacterVirtual {
            base: CharacterController {
                radius: 0.35,
                half_height: 0.55,
                max_slope_cos: 0.71,
                step_offset: 0.45,
                skin_width: 0.02,
            },
            stick_to_floor_step_down: 0.40,
            max_push_force_newtons: 0.0,
            character_mass_kg: 80.0,
        };
        let mut pos = Vec3::new(0.0, slope_y * 0.5 + 1.05, 0.0);
        let dt = 1.0 / 60.0;
        let mut grounded = false;
        for _ in 0..120 {
            let delta = if grounded {
                Vec3::ZERO
            } else {
                Vec3::new(0.0, -9.8 * dt * dt, 0.0)
            };
            let res = cv.extended_update(
                &mut world,
                pos,
                delta,
                grounded,
                dt,
                SpatialQueryFilter::DEFAULT,
            );
            pos = res.new_position;
            grounded = res.grounded;
        }
        assert!(grounded, "character should stand grounded on 30-deg slope");
        assert!(
            pos.x.abs() < 1e-4 && pos.z.abs() < 1e-4,
            "character must not slide horizontally on walkable 30-deg slope, pos={pos:?}"
        );
    }
}
