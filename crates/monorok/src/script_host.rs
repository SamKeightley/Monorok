//! Facade [`monorok_script::ScriptHost`].
//!
//! Physics builtins call `monorok-physics` when the `physics` feature is enabled. Navmesh queries
//! call `monorok-ai` when the `ai` feature is enabled. A disabled feature returns a script error.
//! Audio, animation, and VFX builtins only touch ECS, so they stay inside the VM.

use monorok_core::Vec3;
use monorok_ecs::{Entity, World};
use monorok_script::{ScriptError, ScriptHost};

/// Engine host passed into [`monorok_script::LuauVm`] for physics and navmesh builtins.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct MonorokScriptHost;

impl MonorokScriptHost {
    #[must_use]
    pub(crate) const fn new() -> Self {
        Self
    }
}

#[allow(clippy::unused_self)]
impl ScriptHost for MonorokScriptHost {
    fn cast_ray(
        &mut self,
        world: &World,
        origin: Vec3,
        direction: Vec3,
        max_distance: f32,
    ) -> Result<Option<f32>, ScriptError> {
        physics_cast_ray(world, origin, direction, max_distance)
    }

    fn cast_sphere(
        &mut self,
        world: &World,
        origin: Vec3,
        radius: f32,
        direction: Vec3,
        max_distance: f32,
    ) -> Result<Option<f32>, ScriptError> {
        physics_cast_sphere(world, origin, radius, direction, max_distance)
    }

    fn apply_impulse(
        &mut self,
        world: &mut World,
        entity: Entity,
        impulse: Vec3,
    ) -> Result<bool, ScriptError> {
        physics_apply_impulse(world, entity, impulse)
    }

    fn apply_torque_impulse(
        &mut self,
        world: &mut World,
        entity: Entity,
        torque: Vec3,
    ) -> Result<bool, ScriptError> {
        physics_apply_torque(world, entity, torque)
    }

    fn find_path_next(
        &mut self,
        world: &World,
        start: Vec3,
        goal: Vec3,
    ) -> Result<Vec3, ScriptError> {
        ai_find_path_next(world, start, goal)
    }

    fn debug_name(&self) -> &'static str {
        "MonorokScriptHost"
    }

    fn duplicate(&self) -> Box<dyn ScriptHost> {
        Box::new(*self)
    }
}

#[cfg(feature = "physics")]
fn physics_cast_ray(
    world: &World,
    origin: Vec3,
    direction: Vec3,
    max_distance: f32,
) -> Result<Option<f32>, ScriptError> {
    Ok(monorok_physics::cast_ecs_ray_distance(
        world,
        origin,
        direction,
        max_distance,
    ))
}

#[cfg(not(feature = "physics"))]
fn physics_cast_ray(
    world: &World,
    origin: Vec3,
    direction: Vec3,
    max_distance: f32,
) -> Result<Option<f32>, ScriptError> {
    let _ = (world, origin, direction, max_distance);
    Err(feature_disabled("physics.cast_ray", "physics"))
}

#[cfg(feature = "physics")]
fn physics_cast_sphere(
    world: &World,
    origin: Vec3,
    radius: f32,
    direction: Vec3,
    max_distance: f32,
) -> Result<Option<f32>, ScriptError> {
    Ok(monorok_physics::sweep_ecs_sphere_distance(
        world,
        origin,
        radius,
        direction,
        max_distance,
    ))
}

#[cfg(not(feature = "physics"))]
fn physics_cast_sphere(
    world: &World,
    origin: Vec3,
    radius: f32,
    direction: Vec3,
    max_distance: f32,
) -> Result<Option<f32>, ScriptError> {
    let _ = (world, origin, radius, direction, max_distance);
    Err(feature_disabled("physics.cast_sphere", "physics"))
}

#[cfg(feature = "physics")]
fn physics_apply_impulse(
    world: &mut World,
    entity: Entity,
    impulse: Vec3,
) -> Result<bool, ScriptError> {
    Ok(monorok_physics::apply_ecs_linear_impulse(
        world, entity, impulse,
    ))
}

#[cfg(not(feature = "physics"))]
fn physics_apply_impulse(
    world: &mut World,
    entity: Entity,
    impulse: Vec3,
) -> Result<bool, ScriptError> {
    let _ = (world, entity, impulse);
    Err(feature_disabled("physics.apply_impulse", "physics"))
}

#[cfg(feature = "physics")]
fn physics_apply_torque(
    world: &mut World,
    entity: Entity,
    torque: Vec3,
) -> Result<bool, ScriptError> {
    Ok(monorok_physics::apply_ecs_angular_impulse(
        world, entity, torque,
    ))
}

#[cfg(not(feature = "physics"))]
fn physics_apply_torque(
    world: &mut World,
    entity: Entity,
    torque: Vec3,
) -> Result<bool, ScriptError> {
    let _ = (world, entity, torque);
    Err(feature_disabled("physics.apply_torque_impulse", "physics"))
}

#[cfg(feature = "ai")]
fn ai_find_path_next(world: &World, start: Vec3, goal: Vec3) -> Result<Vec3, ScriptError> {
    Ok(query_navmesh_next(world, start, goal))
}

#[cfg(not(feature = "ai"))]
fn ai_find_path_next(world: &World, start: Vec3, goal: Vec3) -> Result<Vec3, ScriptError> {
    let _ = (world, start, goal);
    Err(feature_disabled("ai.find_path_next", "ai"))
}

#[cfg(feature = "ai")]
fn query_navmesh_next(world: &World, start: Vec3, goal: Vec3) -> Vec3 {
    if let Some(nav) = world.resource::<monorok_ai::NavMesh>() {
        if let Some(path) = nav.find_path(start, goal) {
            if let Some(wp) = path.waypoints.get(1).or_else(|| path.waypoints.last()) {
                return wp.position;
            }
        }
    }
    goal
}

#[cfg(any(not(feature = "physics"), not(feature = "ai")))]
fn feature_disabled(builtin: &str, feature: &str) -> ScriptError {
    ScriptError {
        file: String::new(),
        line: 0,
        message: format!("{builtin} requires the monorok `{feature}` feature"),
        traceback: String::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "physics")]
    #[test]
    fn facade_host_casts_rays_and_applies_impulses() {
        use monorok_physics::{PhysicsWorld, RigidBodyDesc};

        let mut world = World::new();
        let mut physics = PhysicsWorld::new();
        let _wall = physics.add_body(RigidBodyDesc {
            position: Vec3::new(0.0, 1.0, -6.0),
            velocity: Vec3::ZERO,
            half_extents: Vec3::splat(1.0),
            inv_mass: 0.0,
            restitution: 0.0,
            friction: 0.5,
        });
        world.insert_resource(physics);

        let mut host = MonorokScriptHost::new();
        let hit = host
            .cast_ray(
                &world,
                Vec3::new(0.0, 1.0, 0.0),
                Vec3::new(0.0, 0.0, -1.0),
                20.0,
            )
            .expect("physics feature can cast");
        let dist = hit.expect("wall is in front of the ray");
        assert!((dist - 5.0).abs() < 1e-3, "front face at z=-5, dist={dist}");

        let hero = world.spawn();
        assert!(host
            .apply_impulse(&mut world, hero, Vec3::new(3.0, 0.0, 0.0))
            .expect("physics feature can impulse"));
        assert_eq!(
            world.velocities.get(hero).expect("velocity").linear,
            Vec3::new(3.0, 0.0, 0.0)
        );
        assert!(host
            .apply_torque_impulse(&mut world, hero, Vec3::new(0.0, 1.5, 0.0))
            .expect("physics feature can torque"));
    }

    #[cfg(feature = "ai")]
    #[test]
    fn facade_host_returns_the_next_navmesh_waypoint() {
        use monorok_ai::{NavMesh, NavMeshBuildConfig};
        use monorok_physics::HeightFieldCollider;

        let mut world = World::new();
        let hf = HeightFieldCollider::new(4, 4, 2.0, &[0.0; 16]);
        let nav = NavMesh::build_from_heightfield(&hf, &NavMeshBuildConfig::default());
        world.insert_resource(nav);

        let mut host = MonorokScriptHost::new();
        let wp = host
            .find_path_next(&world, Vec3::new(-2.0, 0.0, -2.0), Vec3::new(2.0, 0.0, 2.0))
            .expect("ai feature can query the navmesh");
        assert!(
            (wp.x - 1.0).abs() < 1e-3,
            "next waypoint x should stay 1.0, got {}",
            wp.x
        );
    }
}
