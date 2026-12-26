//! Geometry, collider, rigid-body state, manifold, telemetry, and backend trait definitions
//! for `monorok-physics` (`PHY-001`..`PHY-007`).

use monorok_core::{GenerationId, Quat, Vec2, Vec3};

use crate::dynamics6dof::{CollisionLayers, LockedAxes};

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
pub(crate) fn sanitize_collider_shape(shape: ColliderShape) -> ColliderShape {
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
    pub(crate) sleep_frames: u16,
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
pub(crate) struct CachedContactPoint {
    pub(crate) point: Vec3,
    pub(crate) local_a: Vec3,
    pub(crate) local_b: Vec3,
    pub(crate) normal_impulse: f32,
    pub(crate) tangent_impulse: Vec2,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct CachedManifold {
    pub(crate) normal: Vec3,
    pub(crate) points: [CachedContactPoint; 4],
    pub(crate) count: u8,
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
