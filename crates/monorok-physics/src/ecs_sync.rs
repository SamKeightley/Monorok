//! Automatic two-way ECS ↔ `JoltWorld` synchronization and `CollisionEvent` forwarding (`PHY-004`, `PHY-005`).

use monorok_core::Vec3;
use monorok_ecs::{
    DeterministicSystem, Entity, PreviousTransform, RigidBodyMode, Transform, World,
};

use crate::{BodyHandle, ColliderShape, CollisionLayers, JoltWorld, LockedAxes, RigidBodyDesc};

/// Custom marker component turning an ECS collider into a non-solid trigger volume (`PHY-005`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Sensor;

/// Link component binding a `monorok_ecs::Entity` to its live `JoltWorld` `BodyHandle`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PhysicsBodyLink(pub BodyHandle);

/// Deterministic ECS system synchronizing `World` (`Transform`, `Velocity`, `PhysicsBody`,
/// optional `ColliderShape`, `CollisionLayers`, `LockedAxes`, `Sensor`) with [`JoltWorld`]
/// and forwarding [`crate::CollisionEvent`]s into `world.events` (`D-014` Avian replacement).
#[derive(Clone, Debug, Default)]
pub struct PhysicsSyncBridge {
    pub jolt: JoltWorld,
}

/// Steps `jolt` by `dt` seconds while registering new `World::physics_bodies`, pushing kinematic
/// transforms, pulling simulated 6-DOF poses onto every [`PhysicsBodyLink`] entity, and emitting
/// [`crate::CollisionEvent`]s into `world.events` with zero `JoltWorld` cloning.
pub fn sync_jolt_world_step(jolt: &mut JoltWorld, world: &mut World, dt: f32) {
    ensure_bodies_registered_in(jolt, world);
    push_ecs_kinematics_in(jolt, world);
    let _ = jolt.step_deterministic(dt);
    pull_jolt_results_from(jolt, world);
}

fn ensure_bodies_registered_in(jolt: &mut JoltWorld, world: &mut World) {
    let pending: Vec<(Entity, RigidBodyMode, f32, f32)> = world
        .physics_bodies
        .iter()
        .filter(|&(e, _)| world.get_custom::<PhysicsBodyLink>(e).is_none())
        .map(|(e, b)| (e, b.mode, b.mass, b.restitution))
        .collect();

    for (entity, mode, mass, restitution) in pending {
        let tr = world
            .transforms
            .get(entity)
            .copied()
            .unwrap_or(Transform::IDENTITY);
        let vel = world
            .velocities
            .get(entity)
            .map_or(Vec3::ZERO, |v| v.linear);
        let shape = world
            .get_custom::<ColliderShape>(entity)
            .copied()
            .unwrap_or(ColliderShape::Box {
                half_extents: tr.scale * 0.5,
            });
        let inv_mass = match mode {
            RigidBodyMode::Dynamic if mass > 0.0 => 1.0 / mass,
            RigidBodyMode::Static | RigidBodyMode::Kinematic | RigidBodyMode::Dynamic => 0.0,
        };
        let handle = jolt.add_shaped_body(
            RigidBodyDesc {
                position: tr.position,
                velocity: vel,
                half_extents: shape.half_extents(),
                inv_mass,
                restitution,
                friction: 0.6,
            },
            shape,
        );
        if let Some(st) = jolt.body_mut(handle) {
            st.orientation = tr.rotation;
            st.prev_orientation = tr.rotation;
        }
        if let Some(&layers) = world.get_custom::<CollisionLayers>(entity) {
            jolt.set_body_layers(handle, layers);
        }
        if let Some(&locked) = world.get_custom::<LockedAxes>(entity) {
            jolt.set_locked_axes(handle, locked);
        }
        if world.get_custom::<Sensor>(entity).is_some() {
            jolt.set_body_sensor(handle, true);
        }
        world.insert_custom(entity, PhysicsBodyLink(handle));
    }
}

fn push_ecs_kinematics_in(jolt: &mut JoltWorld, world: &World) {
    for (entity, pb) in world.physics_bodies.iter() {
        let Some(PhysicsBodyLink(handle)) = world.get_custom::<PhysicsBodyLink>(entity).copied()
        else {
            continue;
        };
        if pb.mode == RigidBodyMode::Kinematic {
            if let (Some(tr), Some(st)) = (world.transforms.get(entity), jolt.body_mut(handle)) {
                st.position = tr.position;
                st.orientation = tr.rotation;
            }
        }
    }
}

fn pull_jolt_results_from(jolt: &JoltWorld, world: &mut World) {
    let tick = world.tick;
    let linked: Vec<(Entity, BodyHandle)> = world
        .custom_column::<PhysicsBodyLink>()
        .map(|col| col.iter().map(|(e, &PhysicsBodyLink(h))| (e, h)).collect())
        .unwrap_or_default();

    for (entity, handle) in linked {
        let Some(st) = jolt.body(handle) else {
            continue;
        };
        let scale = world.transforms.get(entity).map_or(Vec3::ONE, |t| t.scale);
        world.previous_transforms.insert_tracked(
            entity,
            PreviousTransform(Transform {
                position: st.prev_position,
                rotation: st.prev_orientation,
                scale,
            }),
            tick,
        );
        if let Some(tr) = world.transforms.get_mut_tracked(entity, tick) {
            tr.position = st.position;
            tr.rotation = st.orientation;
        }
        if let Some(vel) = world.velocities.get_mut_tracked(entity, tick) {
            vel.linear = st.velocity;
            vel.angular_y = st.angular_velocity.y;
        }
        if let Some(pb) = world.physics_bodies.get_mut_tracked(entity, tick) {
            pb.sleeping = st.sleeping;
        }
    }

    for &ev in jolt.collision_events() {
        world.send_event(ev);
    }
}

impl PhysicsSyncBridge {
    #[must_use]
    pub fn new(jolt: JoltWorld) -> Self {
        Self { jolt }
    }
}

impl DeterministicSystem for PhysicsSyncBridge {
    fn name(&self) -> &'static str {
        "PhysicsSyncBridge"
    }

    fn run(&mut self, world: &mut World, dt: f32) {
        if let Some(mut res_jolt) = world.remove_resource::<JoltWorld>() {
            sync_jolt_world_step(&mut res_jolt, world, dt);
            world.insert_resource(res_jolt);
        } else {
            sync_jolt_world_step(&mut self.jolt, world, dt);
        }
    }
}
