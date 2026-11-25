//! Jolt Physics `Ragdoll` articulated multi-body rig (`PHY-001`, `PHY-007`) built from
//! capsule/box limb segments connected by conical [`JointConstraint::SwingTwist`] constraints.

use monorok_core::{Quat, Vec3};

use crate::{BodyHandle, ColliderShape, JointConstraint, PhysicsWorld, RigidBodyDesc};

/// Authoring descriptor for a single articulated limb in a [`Ragdoll`] (`Pelvis`, `Torso`, `UpperArm`, etc.).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RagdollPartDesc {
    /// Parent part index in the ragdoll slice (`None` for root pelvis).
    pub parent_index: Option<usize>,
    /// Rest offset relative to the ragdoll root origin.
    pub root_space_offset: Vec3,
    pub shape: ColliderShape,
    pub mass: f32,
    /// Anchor on parent body in parent local space.
    pub parent_anchor: Vec3,
    /// Anchor on this child body in child local space.
    pub child_anchor: Vec3,
    /// Cone/twist axis in parent local space.
    pub twist_axis: Vec3,
    pub max_swing_rad: f32,
    pub min_twist_rad: f32,
    pub max_twist_rad: f32,
}

/// Live articulated ragdoll instance managing its rigid-body limb handles in [`PhysicsWorld`].
#[derive(Clone, Debug)]
pub struct Ragdoll {
    pub bodies: Vec<BodyHandle>,
}

impl Ragdoll {
    /// Spawns a complete articulated ragdoll in `world` at `(root_pos, root_rot)` and links all
    /// parent-child limbs via [`JointConstraint::SwingTwist`].
    #[must_use]
    pub fn spawn(
        world: &mut PhysicsWorld,
        parts: &[RagdollPartDesc],
        root_pos: Vec3,
        root_rot: Quat,
        initial_velocity: Vec3,
    ) -> Self {
        let mut bodies = Vec::with_capacity(parts.len());
        for part in parts {
            let world_pos = root_pos + (root_rot * part.root_space_offset);
            let inv_mass = if part.mass > 0.0 {
                1.0 / part.mass
            } else {
                1.0
            };
            let h = world.add_shaped_body(
                RigidBodyDesc {
                    position: world_pos,
                    velocity: initial_velocity,
                    half_extents: part.shape.half_extents(),
                    inv_mass,
                    restitution: 0.08,
                    friction: 0.75,
                },
                part.shape,
            );
            if let Some(st) = world.body_mut(h) {
                st.orientation = root_rot;
                st.prev_orientation = root_rot;
            }
            bodies.push(h);
        }

        for (idx, part) in parts.iter().enumerate() {
            if let Some(p_idx) = part.parent_index {
                if let (Some(&parent_h), Some(&child_h)) = (bodies.get(p_idx), bodies.get(idx)) {
                    world.add_joint_constraint(JointConstraint::SwingTwist {
                        body_a: parent_h,
                        body_b: child_h,
                        anchor_a: part.parent_anchor,
                        anchor_b: part.child_anchor,
                        twist_axis: part.twist_axis,
                        max_swing_rad: part.max_swing_rad,
                        min_twist_rad: part.min_twist_rad,
                        max_twist_rad: part.max_twist_rad,
                    });
                }
            }
        }

        Self { bodies }
    }

    /// Standard 5-body humanoid ragdoll preset (`Pelvis`, `Torso`, `Head`, `LeftLeg`, `RightLeg`).
    #[must_use]
    pub fn humanoid_preset() -> Vec<RagdollPartDesc> {
        vec![
            RagdollPartDesc {
                parent_index: None,
                root_space_offset: Vec3::new(0.0, 0.95, 0.0),
                shape: ColliderShape::Box {
                    half_extents: Vec3::new(0.18, 0.12, 0.12),
                },
                mass: 16.0,
                parent_anchor: Vec3::ZERO,
                child_anchor: Vec3::ZERO,
                twist_axis: Vec3::Y,
                max_swing_rad: 0.5,
                min_twist_rad: -0.3,
                max_twist_rad: 0.3,
            },
            RagdollPartDesc {
                parent_index: Some(0),
                root_space_offset: Vec3::new(0.0, 1.32, 0.0),
                shape: ColliderShape::Capsule {
                    half_height: 0.18,
                    radius: 0.15,
                },
                mass: 22.0,
                parent_anchor: Vec3::new(0.0, 0.12, 0.0),
                child_anchor: Vec3::new(0.0, -0.25, 0.0),
                twist_axis: Vec3::Y,
                max_swing_rad: 0.55,
                min_twist_rad: -0.45,
                max_twist_rad: 0.45,
            },
            RagdollPartDesc {
                parent_index: Some(1),
                root_space_offset: Vec3::new(0.0, 1.72, 0.0),
                shape: ColliderShape::Sphere { radius: 0.12 },
                mass: 5.0,
                parent_anchor: Vec3::new(0.0, 0.28, 0.0),
                child_anchor: Vec3::new(0.0, -0.12, 0.0),
                twist_axis: Vec3::Y,
                max_swing_rad: 0.65,
                min_twist_rad: -0.8,
                max_twist_rad: 0.8,
            },
            RagdollPartDesc {
                parent_index: Some(0),
                root_space_offset: Vec3::new(-0.12, 0.45, 0.0),
                shape: ColliderShape::Capsule {
                    half_height: 0.28,
                    radius: 0.08,
                },
                mass: 10.0,
                parent_anchor: Vec3::new(-0.12, -0.10, 0.0),
                child_anchor: Vec3::new(0.0, 0.35, 0.0),
                twist_axis: Vec3::NEG_Y,
                max_swing_rad: 0.85,
                min_twist_rad: -0.25,
                max_twist_rad: 0.25,
            },
            RagdollPartDesc {
                parent_index: Some(0),
                root_space_offset: Vec3::new(0.12, 0.45, 0.0),
                shape: ColliderShape::Capsule {
                    half_height: 0.28,
                    radius: 0.08,
                },
                mass: 10.0,
                parent_anchor: Vec3::new(0.12, -0.10, 0.0),
                child_anchor: Vec3::new(0.0, 0.35, 0.0),
                twist_axis: Vec3::NEG_Y,
                max_swing_rad: 0.85,
                min_twist_rad: -0.25,
                max_twist_rad: 0.25,
            },
        ]
    }

    /// Applies a radial blast impulse from `blast_origin` across all limbs with inverse-distance falloff.
    pub fn apply_explosion_impulse(
        &self,
        world: &mut PhysicsWorld,
        blast_origin: Vec3,
        radius: f32,
        peak_impulse: f32,
    ) {
        let r_max = radius.max(0.1);
        for &h in &self.bodies {
            if let Some(b) = world.body(h) {
                let delta = b.position - blast_origin;
                let dist = delta.length();
                if dist < r_max {
                    let dir = if dist > 1e-4 { delta / dist } else { Vec3::Y };
                    let atten = 1.0 - (dist / r_max);
                    world.apply_impulse_at_point(h, dir * (peak_impulse * atten), b.position);
                }
            }
        }
    }

    /// Reads out `(world_position, world_orientation)` for each ragdoll body to drive skeletal rendering.
    #[must_use]
    pub fn sample_limb_poses(&self, world: &PhysicsWorld) -> Vec<(Vec3, Quat)> {
        self.bodies
            .iter()
            .filter_map(|&h| world.body(h).map(|b| (b.position, b.orientation)))
            .collect()
    }
}
