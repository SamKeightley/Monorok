//! Deferred structural ECS `CommandBuffer` applied at deterministic schedule sync points (`ENT-004`).

use std::fmt;

use crate::components::{LocalTransform, Renderable, Transform, Velocity};
use crate::entity::{Component, Entity};
use crate::world::World;
type BoxedWorldCommand = Box<dyn FnOnce(&mut World) + Send>;

enum QueuedWorldCommand {
    Despawn(Entity),
    InsertTransform(Entity, Transform, u64),
    InsertLocalTransform(Entity, LocalTransform, u64),
    InsertVelocity(Entity, Velocity, u64),
    InsertRenderable(Entity, Renderable, u64),
    SetParent { child: Entity, parent: Entity },
    Custom(BoxedWorldCommand),
}

/// Deferred structural mutation queue applied at schedule sync points (`ENT-004`), storing
/// built-in despawn/component/hierarchy commands inline with zero per-command heap boxing.
#[derive(Default)]
pub struct CommandBuffer {
    commands: Vec<QueuedWorldCommand>,
}

impl fmt::Debug for CommandBuffer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CommandBuffer")
            .field("queued_commands", &self.commands.len())
            .finish()
    }
}

impl CommandBuffer {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            commands: Vec::new(),
        }
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.commands.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.commands.is_empty()
    }

    /// Queues spawning an entity and initializing its components via `init`.
    pub fn spawn_with<F>(&mut self, init: F)
    where
        F: FnOnce(&mut World, Entity) + Send + 'static,
    {
        self.commands
            .push(QueuedWorldCommand::Custom(Box::new(move |world| {
                let entity = world.spawn();
                init(world, entity);
            })));
    }

    /// Queues despawning `entity` at the next sync point without heap allocation.
    pub fn despawn(&mut self, entity: Entity) {
        self.commands.push(QueuedWorldCommand::Despawn(entity));
    }

    /// Queues inserting or updating `Transform` on `entity` without heap allocation.
    pub fn insert_transform(&mut self, entity: Entity, transform: Transform, tick: u64) {
        self.commands
            .push(QueuedWorldCommand::InsertTransform(entity, transform, tick));
    }

    /// Queues inserting or updating `LocalTransform` on `entity` without heap allocation.
    pub fn insert_local_transform(&mut self, entity: Entity, local: LocalTransform, tick: u64) {
        self.commands.push(QueuedWorldCommand::InsertLocalTransform(
            entity, local, tick,
        ));
    }

    /// Queues inserting or updating `Velocity` on `entity` without heap allocation.
    pub fn insert_velocity(&mut self, entity: Entity, velocity: Velocity, tick: u64) {
        self.commands
            .push(QueuedWorldCommand::InsertVelocity(entity, velocity, tick));
    }

    /// Queues inserting or updating `Renderable` on `entity` without heap allocation.
    pub fn insert_renderable(&mut self, entity: Entity, renderable: Renderable, tick: u64) {
        self.commands.push(QueuedWorldCommand::InsertRenderable(
            entity, renderable, tick,
        ));
    }

    /// Queues reparenting `child` under `parent` without heap allocation.
    pub fn set_parent(&mut self, child: Entity, parent: Entity) {
        self.commands
            .push(QueuedWorldCommand::SetParent { child, parent });
    }

    /// Queues inserting a custom component `T` onto `entity`.
    pub fn insert_custom<T: Component>(&mut self, entity: Entity, value: T) {
        self.commands
            .push(QueuedWorldCommand::Custom(Box::new(move |world| {
                world.insert_custom(entity, value);
            })));
    }

    /// Applies all queued structural mutations in deterministic FIFO order, retaining capacity.
    pub fn apply(&mut self, world: &mut World) {
        for cmd in self.commands.drain(..) {
            match cmd {
                QueuedWorldCommand::Despawn(e) => {
                    world.despawn(e);
                }
                QueuedWorldCommand::InsertTransform(e, tr, tick) => {
                    if world.is_alive(e) {
                        world.transforms.insert_tracked(e, tr, tick);
                    }
                }
                QueuedWorldCommand::InsertLocalTransform(e, lt, tick) => {
                    if world.is_alive(e) {
                        world.local_transforms.insert_tracked(e, lt, tick);
                    }
                }
                QueuedWorldCommand::InsertVelocity(e, vel, tick) => {
                    if world.is_alive(e) {
                        world.velocities.insert_tracked(e, vel, tick);
                    }
                }
                QueuedWorldCommand::InsertRenderable(e, rend, tick) => {
                    if world.is_alive(e) {
                        world.renderables.insert_tracked(e, rend, tick);
                    }
                }
                QueuedWorldCommand::SetParent { child, parent } => {
                    let _ = world.set_parent(child, parent);
                }
                QueuedWorldCommand::Custom(f) => f(world),
            }
        }
    }
}
