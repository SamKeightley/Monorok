//! Automatic two-way ECS ↔ [`PhysicsWorld`] synchronization, spatial queries, impulses, and
//! [`CollisionEvent`](crate::CollisionEvent) forwarding (`PHY-004`, `PHY-005`, `PHY-007`).

use monorok_core::{Quat, Vec3};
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

/// Private marker distinguishing entities auto-registered from `World::physics_bodies`
/// from entities manually bound via [`PhysicsBodyLink`] (e.g., `EngineContext::bind_physics_body`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct EcsManagedPhysicsBody;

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
    reconcile_despawned_entities_in(physics, world);
    ensure_bodies_registered_in(physics, world);
    push_ecs_kinematics_in(physics, world, dt);
    let _ = physics.step_deterministic(dt);
    restore_kinematic_prev_poses_in(physics);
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
    reconcile_despawned_entities_in(physics, world);
    ensure_bodies_registered_in(physics, world);
    push_ecs_kinematics_in(physics, world, dt);
    let _ = physics.step_deterministic_parallel(pool, dt);
    restore_kinematic_prev_poses_in(physics);
    pull_physics_results_from(physics, world);
}

fn restore_kinematic_prev_poses_in(physics: &mut PhysicsWorld) {
    let saved = std::mem::take(&mut physics.kinematic_prev_poses_scratch);
    for &(handle, prev_pos, prev_rot) in &saved {
        if let Some(st) = physics.body_mut(handle) {
            st.prev_position = prev_pos;
            st.prev_orientation = prev_rot;
        }
    }
    physics.kinematic_prev_poses_scratch = saved;
    physics.kinematic_prev_poses_scratch.clear();
}

fn reconcile_despawned_entities_in(physics: &mut PhysicsWorld, world: &mut World) {
    // 0. Build an O(N) flat stamp table of currently tracked `(entity, handle)` links so step 1
    //    checks membership in O(1) instead of O(N^2) with zero per-tick Vec allocations (`GEN-008`).
    let zero_handle = BodyHandle {
        index: 0,
        generation: 0,
    };
    physics.ecs_sync_seen_stamp = physics.ecs_sync_seen_stamp.wrapping_add(1);
    if physics.ecs_sync_seen_stamp == 0 {
        physics.ecs_sync_tracked.fill((0, 0, zero_handle));
        physics.ecs_sync_seen_stamp = 1;
    }
    let stamp = physics.ecs_sync_seen_stamp;
    for &(e, h) in &physics.ecs_entity_links {
        let slot = e.index as usize;
        if slot >= physics.ecs_sync_tracked.len() {
            physics
                .ecs_sync_tracked
                .resize(slot + 1, (0, 0, zero_handle));
        }
        physics.ecs_sync_tracked[slot] = (stamp, e.generation, h);
    }

    // 1. Track any externally-linked entities still present in `world`, and strip links from
    //    dead entities or ECS-managed entities whose `PhysicsBody` component was removed.
    let mut orphaned_entities = std::mem::take(&mut physics.ecs_sync_orphans_scratch);
    orphaned_entities.clear();
    if let Some(col) = world.custom_column::<PhysicsBodyLink>() {
        for (entity, &PhysicsBodyLink(handle)) in col.iter() {
            let missing_managed_pb = world.contains_custom::<EcsManagedPhysicsBody>(entity)
                && world.physics_bodies.get(entity).is_none();
            if !world.is_alive(entity) || missing_managed_pb {
                orphaned_entities.push((entity, handle));
            } else if physics.body(handle).is_some() {
                let slot = entity.index as usize;
                let already_tracked = physics
                    .ecs_sync_tracked
                    .get(slot)
                    .is_some_and(|&(s, g, h)| s == stamp && g == entity.generation && h == handle);
                if !already_tracked {
                    physics.ecs_entity_links.push((entity, handle));
                    if slot >= physics.ecs_sync_tracked.len() {
                        physics
                            .ecs_sync_tracked
                            .resize(slot + 1, (0, 0, zero_handle));
                    }
                    physics.ecs_sync_tracked[slot] = (stamp, entity.generation, handle);
                }
            }
        }
    }
    for &(entity, handle) in &orphaned_entities {
        let _ = physics.remove_body(handle);
        if world.is_alive(entity) {
            let _ = world.remove_custom::<PhysicsBodyLink>(entity);
            let _ = world.remove_custom::<EcsManagedPhysicsBody>(entity);
        }
    }
    orphaned_entities.clear();
    physics.ecs_sync_orphans_scratch = orphaned_entities;

    // 2. Remove physics bodies whose owning ECS entities were despawned (or unlinked) so no ghost
    //    colliders remain in the simulation.
    let mut stale_handles = std::mem::take(&mut physics.ecs_sync_stale_handles_scratch);
    let mut unlink_entities = std::mem::take(&mut physics.ecs_sync_unlink_scratch);
    stale_handles.clear();
    unlink_entities.clear();
    for &(entity, handle) in &physics.ecs_entity_links {
        let alive = world.is_alive(entity);
        let is_managed = alive && world.contains_custom::<EcsManagedPhysicsBody>(entity);
        let pb_ok = !is_managed || world.physics_bodies.get(entity).is_some();
        let linked_same =
            alive && world.get_custom::<PhysicsBodyLink>(entity) == Some(&PhysicsBodyLink(handle));
        if !alive || !pb_ok || !linked_same {
            stale_handles.push(handle);
            if alive && !pb_ok && linked_same {
                unlink_entities.push(entity);
            }
        }
    }
    for &handle in &stale_handles {
        let _ = physics.remove_body(handle);
    }
    for &entity in &unlink_entities {
        let _ = world.remove_custom::<PhysicsBodyLink>(entity);
        let _ = world.remove_custom::<EcsManagedPhysicsBody>(entity);
    }
    stale_handles.clear();
    unlink_entities.clear();
    physics.ecs_sync_stale_handles_scratch = stale_handles;
    physics.ecs_sync_unlink_scratch = unlink_entities;

    let mut links = std::mem::take(&mut physics.ecs_entity_links);
    links.retain(|&(entity, handle)| {
        let alive = world.is_alive(entity);
        let is_managed = alive && world.contains_custom::<EcsManagedPhysicsBody>(entity);
        let pb_ok = !is_managed || world.physics_bodies.get(entity).is_some();
        alive
            && pb_ok
            && world.get_custom::<PhysicsBodyLink>(entity) == Some(&PhysicsBodyLink(handle))
            && physics.body(handle).is_some()
    });
    physics.ecs_entity_links = links;
}

fn ensure_bodies_registered_in(physics: &mut PhysicsWorld, world: &mut World) {
    let mut pending = std::mem::take(&mut physics.ecs_sync_pending_scratch);
    pending.clear();
    for (e, b) in world.physics_bodies.iter() {
        if world.get_custom::<PhysicsBodyLink>(e).is_none() {
            pending.push((e, b.mode, b.mass, b.restitution));
        }
    }

    for &(entity, mode, mass, restitution) in &pending {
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
        world.insert_custom(entity, EcsManagedPhysicsBody);
        physics.ecs_entity_links.push((entity, handle));
    }
    pending.clear();
    physics.ecs_sync_pending_scratch = pending;
}

fn push_ecs_kinematics_in(physics: &mut PhysicsWorld, world: &World, dt: f32) {
    let valid_dt = dt.is_finite() && dt > 1e-6;
    physics.kinematic_prev_poses_scratch.clear();
    for (entity, pb) in world.physics_bodies.iter() {
        let Some(PhysicsBodyLink(handle)) = world.get_custom::<PhysicsBodyLink>(entity).copied()
        else {
            continue;
        };
        if pb.mode != RigidBodyMode::Kinematic {
            continue;
        }
        let (Some(tr), Some(cur)) = (world.transforms.get(entity), physics.body(handle).copied())
        else {
            continue;
        };
        if !crate::vec3_is_finite(tr.position) || !crate::quat_is_finite(tr.rotation) {
            continue;
        }
        let rot_norm_sq = tr.rotation.dot(tr.rotation);
        let next_rot = if rot_norm_sq > 1e-12 {
            tr.rotation.normalize()
        } else {
            Quat::IDENTITY
        };
        let (lin_vel, ang_vel) = if valid_dt {
            let raw_lin = (tr.position - cur.position) / dt;
            let lin = if crate::vec3_is_finite(raw_lin) {
                raw_lin
            } else {
                Vec3::ZERO
            };
            let mut dq = next_rot * cur.orientation.conjugate();
            if dq.w < 0.0 {
                dq = Quat::new(-dq.x, -dq.y, -dq.z, -dq.w);
            }
            let v = Vec3::new(dq.x, dq.y, dq.z);
            let sin_half = v.length();
            let rot_vec = if sin_half > 1e-6 {
                (v / sin_half) * (2.0 * sin_half.atan2(dq.w))
            } else {
                v * 2.0
            };
            let raw_ang = rot_vec / dt;
            let ang = if crate::vec3_is_finite(raw_ang) {
                raw_ang
            } else {
                Vec3::ZERO
            };
            (lin, ang)
        } else {
            (Vec3::ZERO, Vec3::ZERO)
        };

        // Always record pre-push pose so `step_deterministic` does not clobber kinematic
        // render interpolation (`prev_position` -> `position`) before `pull_physics_results_from`.
        physics
            .kinematic_prev_poses_scratch
            .push((handle, cur.position, cur.orientation));

        let pose_changed = (tr.position - cur.position).length_sq() > 1e-12
            || cur.orientation.dot(next_rot).abs() < 1.0 - 1e-6;
        let vel_changed = (lin_vel - cur.velocity).length_sq() > 1e-12
            || (ang_vel - cur.angular_velocity).length_sq() > 1e-12;
        let moving = lin_vel.length_sq() > 1e-10 || ang_vel.length_sq() > 1e-10;
        if pose_changed || vel_changed || cur.sleeping == moving {
            if let Some(st) = physics.body_mut(handle) {
                st.prev_position = cur.position;
                st.prev_orientation = cur.orientation;
                st.position = tr.position;
                st.orientation = next_rot;
                st.velocity = lin_vel;
                st.angular_velocity = ang_vel;
                st.sleeping = !moving;
            }
        }
    }
}

fn pull_physics_results_from(physics: &mut PhysicsWorld, world: &mut World) {
    let tick = world.tick;
    let mut linked = std::mem::take(&mut physics.ecs_sync_linked_scratch);
    linked.clear();
    if let Some(col) = world.custom_column::<PhysicsBodyLink>() {
        for (e, &PhysicsBodyLink(h)) in col.iter() {
            linked.push((e, h));
        }
    }

    for &(entity, handle) in &linked {
        let Some(st) = physics.body(handle) else {
            continue;
        };
        let grounded = physics.is_body_grounded(handle);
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
            if !st.sleeping {
                pb.grounded = grounded;
            }
        }
    }
    linked.clear();
    physics.ecs_sync_linked_scratch = linked;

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
