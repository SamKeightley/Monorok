//! Automatic two-way ECS ↔ [`PhysicsWorld`] synchronization, spatial queries, impulses, and
//! [`CollisionEvent`](crate::CollisionEvent) forwarding (`PHY-004`, `PHY-005`, `PHY-007`).

use monorok_core::Vec3;
use monorok_ecs::{
    DeterministicSystem, Entity, PreviousTransform, RigidBodyMode, Transform, Velocity, World,
};

use crate::{
    Aabb, BodyHandle, ColliderShape, CollisionLayers, LockedAxes, PhysicsWorld, RigidBodyDesc,
};

/// Custom marker component turning an ECS collider into a non-solid trigger volume (`PHY-005`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Sensor;

/// Link component binding a `monorok_ecs::Entity` to its live [`PhysicsWorld`] [`BodyHandle`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PhysicsBodyLink(pub BodyHandle);

/// Deterministic ECS system synchronizing `World` (`Transform`, `Velocity`, `PhysicsBody`,
/// optional `ColliderShape`, `CollisionLayers`, `LockedAxes`, `Sensor`) with [`PhysicsWorld`]
/// and forwarding [`crate::CollisionEvent`]s into `world.events` (`D-014`).
#[derive(Clone, Debug, Default)]
pub struct PhysicsSyncBridge {
    pub physics: PhysicsWorld,
}

/// Steps `physics` by `dt` seconds while registering new `World::physics_bodies`, pushing kinematic
/// transforms, pulling simulated 6-DOF poses onto every [`PhysicsBodyLink`] entity, and emitting
/// [`crate::CollisionEvent`]s into `world.events` with zero `PhysicsWorld` cloning.
pub fn sync_physics_world_step(physics: &mut PhysicsWorld, world: &mut World, dt: f32) {
    ensure_bodies_registered_in(physics, world);
    push_ecs_kinematics_in(physics, world);
    let _ = physics.step_deterministic(dt);
    pull_physics_results_from(physics, world);
}

/// Parallel multi-core variant of [`sync_physics_world_step`] solving independent simulation islands
/// across `pool` worker threads with zero steady-state heap allocations (`DET-004`, `GEN-008`).
pub fn sync_physics_world_step_parallel(
    physics: &mut PhysicsWorld,
    world: &mut World,
    pool: &monorok_core::JobPool,
    dt: f32,
) {
    ensure_bodies_registered_in(physics, world);
    push_ecs_kinematics_in(physics, world);
    let _ = physics.step_deterministic_parallel(pool, dt);
    pull_physics_results_from(physics, world);
}

fn ensure_bodies_registered_in(physics: &mut PhysicsWorld, world: &mut World) {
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
        let handle = physics.add_shaped_body(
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
        if let Some(st) = physics.body_mut(handle) {
            st.orientation = tr.rotation;
            st.prev_orientation = tr.rotation;
        }
        if let Some(&layers) = world.get_custom::<CollisionLayers>(entity) {
            physics.set_body_layers(handle, layers);
        }
        if let Some(&locked) = world.get_custom::<LockedAxes>(entity) {
            physics.set_locked_axes(handle, locked);
        }
        if world.get_custom::<Sensor>(entity).is_some() {
            physics.set_body_sensor(handle, true);
        }
        world.insert_custom(entity, PhysicsBodyLink(handle));
    }
}

fn push_ecs_kinematics_in(physics: &mut PhysicsWorld, world: &World) {
    for (entity, pb) in world.physics_bodies.iter() {
        let Some(PhysicsBodyLink(handle)) = world.get_custom::<PhysicsBodyLink>(entity).copied()
        else {
            continue;
        };
        if pb.mode == RigidBodyMode::Kinematic {
            if let (Some(tr), Some(st)) = (world.transforms.get(entity), physics.body_mut(handle)) {
                st.position = tr.position;
                st.orientation = tr.rotation;
            }
        }
    }
}

fn pull_physics_results_from(physics: &PhysicsWorld, world: &mut World) {
    let tick = world.tick;
    let linked: Vec<(Entity, BodyHandle)> = world
        .custom_column::<PhysicsBodyLink>()
        .map(|col| col.iter().map(|(e, &PhysicsBodyLink(h))| (e, h)).collect())
        .unwrap_or_default();

    for (entity, handle) in linked {
        let Some(st) = physics.body(handle) else {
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

    for &ev in physics.collision_events() {
        world.send_event(ev);
    }
}

/// Casts a ray against the `World`-hosted [`PhysicsWorld`] (or [`PhysicsSyncBridge`]), falling back
/// to `World::physics_bodies` AABB slab intersection when no [`PhysicsWorld`] resource is present.
#[must_use]
pub fn cast_ecs_ray_distance(world: &World, origin: Vec3, dir: Vec3, max_d: f32) -> Option<f32> {
    if let Some(pw) = world.resource::<PhysicsWorld>() {
        return pw.cast_ray(origin, dir, max_d).map(|h| h.distance);
    }
    if let Some(bridge) = world.resource::<PhysicsSyncBridge>() {
        return bridge
            .physics
            .cast_ray(origin, dir, max_d)
            .map(|h| h.distance);
    }
    let unit = dir.normalize_or_zero();
    if unit == Vec3::ZERO || max_d <= 0.0 {
        return None;
    }
    let mut best: Option<f32> = None;
    let mut limit = max_d;
    for (e, _) in world.physics_bodies.iter() {
        let Some(tr) = world.transforms.get(e) else {
            continue;
        };
        let aabb = Aabb::from_center_extents(tr.position, tr.scale * 0.5);
        if let Some((t, _)) = aabb.cast_ray(origin, unit, limit) {
            limit = t;
            best = Some(t);
        }
    }
    best
}

/// Sweeps a sphere of `radius` along `dir` up to `max_d` against the `World`-hosted [`PhysicsWorld`].
#[must_use]
pub fn sweep_ecs_sphere_distance(
    world: &World,
    origin: Vec3,
    radius: f32,
    dir: Vec3,
    max_d: f32,
) -> Option<f32> {
    if let Some(pw) = world.resource::<PhysicsWorld>() {
        return pw
            .sweep_sphere(origin, radius, dir, max_d)
            .map(|h| h.distance);
    }
    if let Some(bridge) = world.resource::<PhysicsSyncBridge>() {
        return bridge
            .physics
            .sweep_sphere(origin, radius, dir, max_d)
            .map(|h| h.distance);
    }
    cast_ecs_ray_distance(world, origin, dir, max_d)
}

/// Applies a center-of-mass linear impulse to `entity` inside [`PhysicsWorld`] (or `World::velocities` fallback).
pub fn apply_ecs_linear_impulse(world: &mut World, entity: Entity, impulse: Vec3) -> bool {
    if !world.is_alive(entity) {
        return false;
    }
    if let Some(PhysicsBodyLink(handle)) = world.get_custom::<PhysicsBodyLink>(entity).copied() {
        if let Some(pw) = world.resource_mut::<PhysicsWorld>() {
            if let Some(pos) = pw.body(handle).map(|b| b.position) {
                pw.apply_impulse_at_point(handle, impulse, pos);
                return true;
            }
        }
        if let Some(bridge) = world.resource_mut::<PhysicsSyncBridge>() {
            if let Some(pos) = bridge.physics.body(handle).map(|b| b.position) {
                bridge.physics.apply_impulse_at_point(handle, impulse, pos);
                return true;
            }
        }
    }
    let tick = world.tick;
    let cur = world
        .velocities
        .get(entity)
        .map_or(Vec3::ZERO, |v| v.linear);
    world
        .velocities
        .insert_tracked(entity, Velocity::from_linear(cur + impulse), tick);
    true
}

/// Applies a world-space torque impulse to `entity` inside [`PhysicsWorld`] (or `Velocity::angular_y` fallback).
pub fn apply_ecs_angular_impulse(world: &mut World, entity: Entity, torque: Vec3) -> bool {
    if !world.is_alive(entity) {
        return false;
    }
    if let Some(PhysicsBodyLink(handle)) = world.get_custom::<PhysicsBodyLink>(entity).copied() {
        if let Some(pw) = world.resource_mut::<PhysicsWorld>() {
            if pw.apply_angular_impulse(handle, torque) {
                return true;
            }
        }
        if let Some(bridge) = world.resource_mut::<PhysicsSyncBridge>() {
            if bridge.physics.apply_angular_impulse(handle, torque) {
                return true;
            }
        }
    }
    let tick = world.tick;
    let mut vel = world
        .velocities
        .get(entity)
        .copied()
        .unwrap_or_else(|| Velocity::from_linear(Vec3::ZERO));
    vel.angular_y += torque.y;
    world.velocities.insert_tracked(entity, vel, tick);
    true
}

impl PhysicsSyncBridge {
    #[must_use]
    pub fn new(physics: PhysicsWorld) -> Self {
        Self { physics }
    }
}

impl DeterministicSystem for PhysicsSyncBridge {
    fn name(&self) -> &'static str {
        "PhysicsSyncBridge"
    }

    fn run(&mut self, world: &mut World, dt: f32) {
        if let Some(mut res_physics) = world.remove_resource::<PhysicsWorld>() {
            sync_physics_world_step(&mut res_physics, world, dt);
            world.insert_resource(res_physics);
        } else {
            sync_physics_world_step(&mut self.physics, world, dt);
        }
    }
}
