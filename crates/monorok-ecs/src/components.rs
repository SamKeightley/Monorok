//! Built-in ECS spatial/physics/render/audio/light components (`MATH-002`, `ENT-006`, `PHY-003`),
//! component reflection metadata (`ENT-005`), and archetype masks (`ENT-001`).

use std::collections::BTreeMap;

use monorok_core::{Mat4, Quat, StableId, Vec3};

use crate::entity::Entity;
// ============================================================================
// Built-In Core Components (`MATH-002`, `ENT-006`, `PHY-003`)
// ============================================================================

/// Full 3D spatial translation, unit-quaternion orientation, and non-uniform scale.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Transform {
    pub position: Vec3,
    pub rotation: Quat,
    pub scale: Vec3,
}

impl Default for Transform {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl Transform {
    pub const IDENTITY: Self = Self {
        position: Vec3::ZERO,
        rotation: Quat::IDENTITY,
        scale: Vec3::ONE,
    };

    #[must_use]
    pub const fn from_xyz(x: f32, y: f32, z: f32) -> Self {
        Self::from_position(Vec3::new(x, y, z))
    }

    #[must_use]
    pub const fn from_position(position: Vec3) -> Self {
        Self {
            position,
            rotation: Quat::IDENTITY,
            scale: Vec3::ONE,
        }
    }

    #[must_use]
    pub fn with_rotation_y(mut self, yaw_radians: f32) -> Self {
        self.rotation = Quat::from_rotation_y(yaw_radians);
        self
    }

    #[must_use]
    pub const fn with_uniform_scale(mut self, uniform: f32) -> Self {
        self.scale = Vec3::splat(uniform);
        self
    }

    #[must_use]
    pub fn forward(&self) -> Vec3 {
        self.rotation * Vec3::NEG_Z
    }

    #[must_use]
    pub fn right(&self) -> Vec3 {
        self.rotation * Vec3::X
    }

    #[must_use]
    pub fn up(&self) -> Vec3 {
        self.rotation * Vec3::Y
    }

    #[must_use]
    pub fn to_matrix(&self) -> Mat4 {
        Mat4::from_scale_rotation_translation(self.scale, self.rotation, self.position)
    }

    /// Composes `self` (parent world transform) with `child` (local transform).
    #[must_use]
    pub fn mul_transform(&self, child: &Self) -> Self {
        let scaled_offset = self.scale.component_mul(child.position);
        Self {
            position: self.position + (self.rotation * scaled_offset),
            rotation: (self.rotation * child.rotation).normalize(),
            scale: self.scale.component_mul(child.scale),
        }
    }

    /// Smoothly blends between `self` (previous tick) and `next` (current tick) by `alpha` (`PHY-003`).
    #[must_use]
    pub fn interpolate(&self, next: &Self, alpha: f32) -> Self {
        let t = alpha.clamp(0.0, 1.0);
        Self {
            position: self.position.lerp(next.position, t),
            rotation: self.rotation.slerp(next.rotation, t),
            scale: self.scale.lerp(next.scale, t),
        }
    }
}

/// Previous fixed-tick transform snapshot used for jitter-free render extraction (`PHY-003`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PreviousTransform(pub Transform);

/// Linear and angular velocity integrated each fixed simulation tick.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Velocity {
    pub linear: Vec3,
    pub angular_y: f32,
}

impl Velocity {
    #[must_use]
    pub const fn from_linear(linear: Vec3) -> Self {
        Self {
            linear,
            angular_y: 0.0,
        }
    }
}

/// Parent relationship component for ECS-native hierarchies (`ENT-006`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Parent(pub Entity);

/// Ordered child list component for ECS-native hierarchies (`ENT-006`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Children(pub Vec<Entity>);

/// Parent-relative 3D transform (`position + rotation + scale`) cascaded into world [`Transform`]
/// by [`crate::World::propagate_hierarchy`] and [`crate::HierarchyPropagateSystem`] (`ENT-006`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct LocalTransform(pub Transform);

impl LocalTransform {
    #[must_use]
    pub const fn from_xyz(x: f32, y: f32, z: f32) -> Self {
        Self(Transform::from_xyz(x, y, z))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RigidBodyMode {
    Static,
    Dynamic,
    Kinematic,
}

/// Physics body state synchronized with `monorok-physics`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PhysicsBody {
    pub mode: RigidBodyMode,
    pub mass: f32,
    pub restitution: f32,
    pub grounded: bool,
    pub sleeping: bool,
}

/// Renderable meshlet cluster and material slot consumed by `monorok-render`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Renderable {
    pub meshlet_asset_id: u32,
    pub material_slot: u32,
    pub cast_shadows: bool,
    pub visible: bool,
    pub culled: bool,
}

/// Ground-anchored horizontal wind shear applied to a rendered instance's world `3×4` affine
/// matrix (`x' = x + shear_x * (y - base_y)`, `z' = z + shear_z * (y - base_y)`, `y' = y`).
///
/// Keeps roots and ground-touching foliage strictly planted at `y = base_y` with zero vertical
/// lift or sinking while swaying freely in 360° with live wind gusts and direction, at zero
/// `BLAS` refit cost and with exact motion vectors via `prev_shear_xz`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct WindShear {
    pub shear_xz: [f32; 2],
    pub prev_shear_xz: [f32; 2],
    pub base_y: f32,
}

impl WindShear {
    /// Applies horizontal wind shear `(sx, sz)` anchored at world height `self.base_y` on the
    /// left of row-major `3×4` affine world matrix `mat`.
    ///
    /// For any world point `(x, y, z) = mat * v`:
    /// - `x' = x + sx * (y - base_y)`
    /// - `y' = y` (strictly zero vertical displacement)
    /// - `z' = z + sz * (y - base_y)`
    #[inline]
    #[must_use]
    pub fn apply_to_3x4(&self, mut mat: [[f32; 4]; 3], shear_xz: [f32; 2]) -> [[f32; 4]; 3] {
        let sx = shear_xz[0];
        let sz = shear_xz[1];
        if sx == 0.0 && sz == 0.0 {
            return mat;
        }
        let r1 = mat[1];
        mat[0][0] += sx * r1[0];
        mat[0][1] += sx * r1[1];
        mat[0][2] += sx * r1[2];
        mat[0][3] += sx * (r1[3] - self.base_y);
        mat[2][0] += sz * r1[0];
        mat[2][1] += sz * r1[1];
        mat[2][2] += sz * r1[2];
        mat[2][3] += sz * (r1[3] - self.base_y);
        mat
    }
}

/// Spatial audio emitter synchronized with `monorok-audio`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AudioEmitter {
    pub bus_id: u16,
    pub gain_db: f32,
    pub occluded: bool,
    pub attenuation: f32,
}

/// Dynamic omnidirectional punctual light consumed by `monorok-render` and hardware RT `ReSTIR DI` (`REN-003`, `REN-M04`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PointLight {
    pub color: Vec3,
    pub intensity_lumens: f32,
    pub range_m: f32,
    pub source_radius_m: f32,
    pub cast_shadows: bool,
}

impl Default for PointLight {
    fn default() -> Self {
        Self {
            color: Vec3::new(1.0, 0.94, 0.84),
            intensity_lumens: 12.0,
            range_m: 16.0,
            source_radius_m: 0.06,
            cast_shadows: true,
        }
    }
}

/// Dynamic cone spotlight (`Transform::forward()` = `-Z` axis) consumed by hardware RT `ReSTIR DI` & volumetrics (`REN-003`, `REN-M04`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpotLight {
    pub color: Vec3,
    pub intensity_lumens: f32,
    pub range_m: f32,
    pub inner_cone_rad: f32,
    pub outer_cone_rad: f32,
    pub source_radius_m: f32,
    pub cast_shadows: bool,
}

impl Default for SpotLight {
    fn default() -> Self {
        Self {
            color: Vec3::new(1.0, 0.96, 0.90),
            intensity_lumens: 24.0,
            range_m: 25.0,
            inner_cone_rad: 0.30,
            outer_cone_rad: 0.55,
            source_radius_m: 0.08,
            cast_shadows: true,
        }
    }
}

// ============================================================================
// Component Reflection Metadata (`ENT-005`)
// ============================================================================

/// Scalar/composite field type reflected for editor inspectors and serialization (`ENT-005`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReflectedFieldKind {
    Bool,
    U16,
    U32,
    F32,
    Vec3,
    Quat,
    EntityHandle,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FieldMeta {
    pub name: &'static str,
    pub kind: ReflectedFieldKind,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ComponentMeta {
    pub type_name: &'static str,
    pub stable_id: StableId,
    pub fields: Vec<FieldMeta>,
}

/// Runtime component reflection registry driving editor inspectors, schemas, and scene serialization (`ENT-005`).
#[derive(Clone, Debug)]
pub struct ReflectionRegistry {
    components: BTreeMap<StableId, ComponentMeta>,
}

impl Default for ReflectionRegistry {
    fn default() -> Self {
        Self::with_builtins()
    }
}

impl ReflectionRegistry {
    #[must_use]
    #[allow(clippy::too_many_lines)]
    pub fn with_builtins() -> Self {
        let mut reg = Self {
            components: BTreeMap::new(),
        };
        reg.register(
            "Transform",
            vec![
                FieldMeta {
                    name: "position",
                    kind: ReflectedFieldKind::Vec3,
                },
                FieldMeta {
                    name: "rotation",
                    kind: ReflectedFieldKind::Quat,
                },
                FieldMeta {
                    name: "scale",
                    kind: ReflectedFieldKind::Vec3,
                },
            ],
        );
        reg.register(
            "Velocity",
            vec![
                FieldMeta {
                    name: "linear",
                    kind: ReflectedFieldKind::Vec3,
                },
                FieldMeta {
                    name: "angular_y",
                    kind: ReflectedFieldKind::F32,
                },
            ],
        );
        reg.register(
            "Renderable",
            vec![
                FieldMeta {
                    name: "meshlet_asset_id",
                    kind: ReflectedFieldKind::U32,
                },
                FieldMeta {
                    name: "material_slot",
                    kind: ReflectedFieldKind::U32,
                },
                FieldMeta {
                    name: "cast_shadows",
                    kind: ReflectedFieldKind::Bool,
                },
                FieldMeta {
                    name: "visible",
                    kind: ReflectedFieldKind::Bool,
                },
            ],
        );
        reg.register(
            "PointLight",
            vec![
                FieldMeta {
                    name: "color",
                    kind: ReflectedFieldKind::Vec3,
                },
                FieldMeta {
                    name: "intensity_lumens",
                    kind: ReflectedFieldKind::F32,
                },
                FieldMeta {
                    name: "range_m",
                    kind: ReflectedFieldKind::F32,
                },
            ],
        );
        reg.register(
            "SpotLight",
            vec![
                FieldMeta {
                    name: "color",
                    kind: ReflectedFieldKind::Vec3,
                },
                FieldMeta {
                    name: "intensity_lumens",
                    kind: ReflectedFieldKind::F32,
                },
                FieldMeta {
                    name: "range_m",
                    kind: ReflectedFieldKind::F32,
                },
                FieldMeta {
                    name: "outer_cone_rad",
                    kind: ReflectedFieldKind::F32,
                },
            ],
        );
        reg.register(
            "LocalTransform",
            vec![
                FieldMeta {
                    name: "position",
                    kind: ReflectedFieldKind::Vec3,
                },
                FieldMeta {
                    name: "rotation",
                    kind: ReflectedFieldKind::Quat,
                },
                FieldMeta {
                    name: "scale",
                    kind: ReflectedFieldKind::Vec3,
                },
            ],
        );
        reg
    }

    pub fn register(&mut self, type_name: &'static str, fields: Vec<FieldMeta>) -> StableId {
        let stable_id = StableId::from_path(type_name);
        self.components.insert(
            stable_id,
            ComponentMeta {
                type_name,
                stable_id,
                fields,
            },
        );
        stable_id
    }

    #[must_use]
    pub fn get_by_name(&self, type_name: &str) -> Option<&ComponentMeta> {
        self.components.get(&StableId::from_path(type_name))
    }

    pub fn iter(&self) -> impl Iterator<Item = (&StableId, &ComponentMeta)> {
        self.components.iter()
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.components.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.components.is_empty()
    }
}

// ============================================================================
// Archetype Summary & Friendly Object-Like `EntityView` (`ENT-001`, `ENT-002`)
// ============================================================================

/// Bitmask summary of built-in component membership grouping entities by shape (`ENT-001`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ArchetypeMask(pub u16);

impl ArchetypeMask {
    pub const TRANSFORM: u16 = 1 << 0;
    pub const VELOCITY: u16 = 1 << 1;
    pub const PHYSICS: u16 = 1 << 2;
    pub const RENDERABLE: u16 = 1 << 3;
    pub const AUDIO: u16 = 1 << 4;
    pub const HIERARCHY: u16 = 1 << 5;
    pub const CUSTOM: u16 = 1 << 6;
    pub const LIGHT: u16 = 1 << 7;
}
