//! Callbacks for script builtins that reach outside ECS and input.
//!
//! Ray casts, impulses, and navmesh queries go through [`ScriptHost`]. The facade supplies the
//! real physics and navmesh implementation. Audio, animation, and VFX builtins only enqueue ECS
//! events or write `AudioEmitter`, so they stay in the VM.

use monorok_core::Vec3;
use monorok_ecs::{Entity, World};

use crate::ScriptError;

/// Physics and navmesh operations invoked by the script VM.
///
/// Implementors must be [`Send`] and [`Sync`] so a [`crate::LuauVm`] that owns the host keeps
/// those auto-traits. Sandbox capability checks happen in the VM before these methods run.
pub trait ScriptHost: Send + Sync {
    /// Casts a ray against the host physics world.
    ///
    /// `Ok(None)` is a miss.
    ///
    /// # Errors
    /// Returns a script error when this host cannot run physics queries.
    fn cast_ray(
        &mut self,
        world: &World,
        origin: Vec3,
        direction: Vec3,
        max_distance: f32,
    ) -> Result<Option<f32>, ScriptError>;

    /// Sweeps a sphere along `direction`.
    ///
    /// `Ok(None)` is a miss.
    ///
    /// # Errors
    /// Returns a script error when this host cannot run physics queries.
    fn cast_sphere(
        &mut self,
        world: &World,
        origin: Vec3,
        radius: f32,
        direction: Vec3,
        max_distance: f32,
    ) -> Result<Option<f32>, ScriptError>;

    /// Applies a linear impulse to `entity`.
    ///
    /// `Ok(false)` means the entity is not alive or has no body the host can push.
    ///
    /// # Errors
    /// Returns a script error when this host cannot apply physics impulses.
    fn apply_impulse(
        &mut self,
        world: &mut World,
        entity: Entity,
        impulse: Vec3,
    ) -> Result<bool, ScriptError>;

    /// Applies an angular impulse to `entity`.
    ///
    /// `Ok(false)` means the entity is not alive or has no body the host can torque.
    ///
    /// # Errors
    /// Returns a script error when this host cannot apply physics impulses.
    fn apply_torque_impulse(
        &mut self,
        world: &mut World,
        entity: Entity,
        torque: Vec3,
    ) -> Result<bool, ScriptError>;

    /// Returns the next navmesh waypoint from `start` toward `goal`.
    ///
    /// # Errors
    /// Returns a script error when this host cannot query a navmesh.
    fn find_path_next(
        &mut self,
        world: &World,
        start: Vec3,
        goal: Vec3,
    ) -> Result<Vec3, ScriptError>;

    /// Label stored beside the VM in `Debug` output.
    #[must_use]
    fn debug_name(&self) -> &'static str {
        "ScriptHost"
    }

    /// Clones this host so [`crate::LuauVm`] can derive [`Clone`].
    #[must_use]
    fn duplicate(&self) -> Box<dyn ScriptHost>;
}

/// Host installed by [`crate::LuauVm::new`]. Every physics and navmesh builtin fails with a
/// script error until a real host is supplied.
#[derive(Clone, Copy, Debug, Default)]
pub struct UnavailableScriptHost;

impl ScriptHost for UnavailableScriptHost {
    fn cast_ray(
        &mut self,
        world: &World,
        origin: Vec3,
        direction: Vec3,
        max_distance: f32,
    ) -> Result<Option<f32>, ScriptError> {
        let _ = (world, origin, direction, max_distance);
        Err(unavailable_builtin(self.debug_name(), "physics.cast_ray"))
    }

    fn cast_sphere(
        &mut self,
        world: &World,
        origin: Vec3,
        radius: f32,
        direction: Vec3,
        max_distance: f32,
    ) -> Result<Option<f32>, ScriptError> {
        let _ = (world, origin, radius, direction, max_distance);
        Err(unavailable_builtin(
            self.debug_name(),
            "physics.cast_sphere",
        ))
    }

    fn apply_impulse(
        &mut self,
        world: &mut World,
        entity: Entity,
        impulse: Vec3,
    ) -> Result<bool, ScriptError> {
        let _ = (world, entity, impulse);
        Err(unavailable_builtin(
            self.debug_name(),
            "physics.apply_impulse",
        ))
    }

    fn apply_torque_impulse(
        &mut self,
        world: &mut World,
        entity: Entity,
        torque: Vec3,
    ) -> Result<bool, ScriptError> {
        let _ = (world, entity, torque);
        Err(unavailable_builtin(
            self.debug_name(),
            "physics.apply_torque_impulse",
        ))
    }

    fn find_path_next(
        &mut self,
        world: &World,
        start: Vec3,
        goal: Vec3,
    ) -> Result<Vec3, ScriptError> {
        let _ = (world, start, goal);
        Err(unavailable_builtin(self.debug_name(), "ai.find_path_next"))
    }

    fn debug_name(&self) -> &'static str {
        "UnavailableScriptHost"
    }

    fn duplicate(&self) -> Box<dyn ScriptHost> {
        Box::new(*self)
    }
}

pub(crate) fn unavailable_builtin(host: &str, builtin: &str) -> ScriptError {
    ScriptError {
        file: String::new(),
        line: 0,
        message: format!("{builtin} is unavailable on script host `{host}`"),
        traceback: String::new(),
    }
}

/// Deterministic stand-in used by `monorok-script` tests. It never links physics or AI.
#[cfg(test)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct TestScriptHost {
    pub ray: Option<f32>,
    pub sphere: Option<f32>,
    pub impulse: bool,
    pub torque: bool,
    pub waypoint: Vec3,
}

#[cfg(test)]
impl Default for TestScriptHost {
    fn default() -> Self {
        Self {
            ray: None,
            sphere: None,
            impulse: true,
            torque: true,
            waypoint: Vec3::ZERO,
        }
    }
}

#[cfg(test)]
impl ScriptHost for TestScriptHost {
    fn cast_ray(
        &mut self,
        world: &World,
        origin: Vec3,
        direction: Vec3,
        max_distance: f32,
    ) -> Result<Option<f32>, ScriptError> {
        let _ = (world, origin, direction, max_distance);
        Ok(self.ray)
    }

    fn cast_sphere(
        &mut self,
        world: &World,
        origin: Vec3,
        radius: f32,
        direction: Vec3,
        max_distance: f32,
    ) -> Result<Option<f32>, ScriptError> {
        let _ = (world, origin, radius, direction, max_distance);
        Ok(self.sphere)
    }

    fn apply_impulse(
        &mut self,
        world: &mut World,
        entity: Entity,
        impulse: Vec3,
    ) -> Result<bool, ScriptError> {
        let _ = (world, entity, impulse);
        Ok(self.impulse)
    }

    fn apply_torque_impulse(
        &mut self,
        world: &mut World,
        entity: Entity,
        torque: Vec3,
    ) -> Result<bool, ScriptError> {
        let _ = (world, entity, torque);
        Ok(self.torque)
    }

    fn find_path_next(
        &mut self,
        world: &World,
        start: Vec3,
        goal: Vec3,
    ) -> Result<Vec3, ScriptError> {
        let _ = (world, start, goal);
        Ok(self.waypoint)
    }

    fn debug_name(&self) -> &'static str {
        "TestScriptHost"
    }

    fn duplicate(&self) -> Box<dyn ScriptHost> {
        Box::new(*self)
    }
}
