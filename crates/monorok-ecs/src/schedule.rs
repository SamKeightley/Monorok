//! Deterministic systems, canonical `FrameSchedule`, and built-in simulation/hierarchy systems (`API-006`).

use std::collections::BTreeMap;
use std::fmt;

use monorok_core::{Quat, Vec3};

use crate::commands::CommandBuffer;
use crate::components::{PreviousTransform, RigidBodyMode, Transform};
use crate::entity::Entity;
use crate::world::World;
// ============================================================================
// Deterministic Systems & Canonical Frame Schedule (`API-006`, `GEN-008`)
// ============================================================================

/// Canonical frame execution stage (`SPEC.md API-006`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ScheduleStage {
    Input,
    FixedUpdate,
    Update,
    LateUpdate,
    RenderExtract,
}

/// Trait implemented by deterministic ECS systems.
pub trait DeterministicSystem: Send + Sync {
    fn name(&self) -> &'static str;
    fn run(&mut self, world: &mut World, dt: f32);
}

/// Ordered deterministic system pipeline for fixed-step simulation.
#[derive(Default)]
pub struct DeterministicSchedule {
    systems: Vec<Box<dyn DeterministicSystem>>,
    command_buffer: CommandBuffer,
}

impl fmt::Debug for DeterministicSchedule {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let names: Vec<&'static str> = self.systems.iter().map(|s| s.name()).collect();
        f.debug_struct("DeterministicSchedule")
            .field("systems", &names)
            .field("command_buffer", &self.command_buffer)
            .finish()
    }
}

impl DeterministicSchedule {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add_system<S: DeterministicSystem + 'static>(&mut self, system: S) -> &mut Self {
        self.systems.push(Box::new(system));
        self
    }

    pub fn commands_mut(&mut self) -> &mut CommandBuffer {
        &mut self.command_buffer
    }

    pub fn step(&mut self, world: &mut World, fixed_dt: f32) {
        for system in &mut self.systems {
            system.run(world, fixed_dt);
        }
        self.command_buffer.apply(world);
        world.tick += 1;
    }
}

/// Multi-stage frame schedule implementing `API-006` (`Input -> FixedUpdate -> Update -> LateUpdate -> RenderExtract`).
#[derive(Default)]
pub struct FrameSchedule {
    stages: BTreeMap<ScheduleStage, Vec<Box<dyn DeterministicSystem>>>,
    commands: CommandBuffer,
}

impl fmt::Debug for FrameSchedule {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FrameSchedule")
            .field("stage_count", &self.stages.len())
            .field("commands", &self.commands)
            .finish()
    }
}

impl FrameSchedule {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add_system<S: DeterministicSystem + 'static>(
        &mut self,
        stage: ScheduleStage,
        system: S,
    ) -> &mut Self {
        self.stages.entry(stage).or_default().push(Box::new(system));
        self
    }

    pub fn run_stage(&mut self, stage: ScheduleStage, world: &mut World, dt: f32) {
        if let Some(systems) = self.stages.get_mut(&stage) {
            for sys in systems {
                sys.run(world, dt);
            }
        }
        self.commands.apply(world);
    }
}

/// Stage 0: Snapshots `Transform` into `PreviousTransform` prior to fixed-step integration (`PHY-003`).
#[derive(Clone, Copy, Debug, Default)]
pub struct CapturePreviousTransformSystem;

impl DeterministicSystem for CapturePreviousTransformSystem {
    fn name(&self) -> &'static str {
        "CapturePreviousTransformSystem"
    }

    fn run(&mut self, world: &mut World, _dt: f32) {
        let tick = world.tick;
        let transforms = &world.transforms;
        let prevs = &mut world.previous_transforms;
        for (entity, &tr) in transforms.iter() {
            prevs.insert_tracked(entity, PreviousTransform(tr), tick);
        }
    }
}

/// Stage 1: Zero-allocation split-borrow gravity, velocity, ground bounce, and sleep integrator.
#[derive(Clone, Copy, Debug, Default)]
pub struct PhysicsIntegrationSystem;

impl DeterministicSystem for PhysicsIntegrationSystem {
    fn name(&self) -> &'static str {
        "PhysicsIntegrationSystem"
    }

    fn run(&mut self, world: &mut World, fixed_dt: f32) {
        let tick = world.tick;
        let bodies = &mut world.physics_bodies;
        let velocities = &mut world.velocities;
        let transforms = &mut world.transforms;

        for (entity, body) in bodies.iter_mut() {
            if body.mode != RigidBodyMode::Dynamic || body.sleeping {
                continue;
            }
            let (Some(vel), Some(tr)) = (
                velocities.get_mut_tracked(entity, tick),
                transforms.get_mut_tracked(entity, tick),
            ) else {
                continue;
            };

            vel.linear.y -= 9.81 * fixed_dt;
            tr.position += vel.linear * fixed_dt;
            if vel.angular_y.abs() > 1e-6 {
                tr.rotation =
                    (tr.rotation * Quat::from_rotation_y(vel.angular_y * fixed_dt)).normalize();
            }

            if tr.position.y <= 0.0 {
                tr.position.y = 0.0;
                body.grounded = true;
                if vel.linear.y.abs() < 0.35 {
                    vel.linear.y = 0.0;
                    vel.linear.x *= 0.8;
                    vel.linear.z *= 0.8;
                    if vel.linear.length_sq() < 0.0025 {
                        vel.linear = Vec3::ZERO;
                        body.sleeping = true;
                    }
                } else {
                    vel.linear.y = -vel.linear.y * body.restitution;
                }
            } else {
                body.grounded = false;
            }
        }
    }
}

/// Stage 2: Zero-allocation split-borrow spatial attenuation and geometric occlusion updater.
#[derive(Clone, Copy, Debug, Default)]
pub struct AcousticOcclusionSystem {
    pub listener_pos: Vec3,
}

impl DeterministicSystem for AcousticOcclusionSystem {
    fn name(&self) -> &'static str {
        "AcousticOcclusionSystem"
    }

    fn run(&mut self, world: &mut World, _fixed_dt: f32) {
        let transforms = &world.transforms;
        let emitters = &mut world.audio_emitters;

        for (entity, emitter) in emitters.iter_mut() {
            let Some(tr) = transforms.get(entity) else {
                continue;
            };
            let dist = tr.position.distance(self.listener_pos);
            emitter.attenuation = (1.0 / (1.0 + dist * 0.05)).clamp(0.05, 1.0);
            emitter.occluded = tr.position.z < -14.0;
        }
    }
}

/// Stage 3: Zero-allocation split-borrow deterministic distance culling for `Renderable` meshlets.
#[derive(Clone, Copy, Debug)]
pub struct RenderCullAndSortSystem {
    pub max_draw_distance: f32,
}

impl Default for RenderCullAndSortSystem {
    fn default() -> Self {
        Self {
            max_draw_distance: 150.0,
        }
    }
}

impl DeterministicSystem for RenderCullAndSortSystem {
    fn name(&self) -> &'static str {
        "RenderCullAndSortSystem"
    }

    fn run(&mut self, world: &mut World, _fixed_dt: f32) {
        let max_sq = self.max_draw_distance * self.max_draw_distance;
        let transforms = &world.transforms;
        let renderables = &mut world.renderables;

        for (entity, rend) in renderables.iter_mut() {
            if let Some(tr) = transforms.get(entity) {
                rend.culled = tr.position.length_sq() > max_sq;
            }
        }
    }
}

/// Reusable per-system scratch buffers for [`HierarchyPropagateSystem`], avoiding steady-state
/// heap allocations in both sequential (`DeterministicSystem`) and parallel (`ParallelWaveSystem`)
/// execution paths.
#[derive(Clone, Debug, Default)]
pub(crate) struct HierarchyScratch {
    pub(crate) stack: Vec<Entity>,
    pub(crate) resolved_words: Vec<u64>,
    pub(crate) on_stack_words: Vec<u64>,
    pub(crate) resolved_transforms: Vec<Option<Transform>>,
}

/// Stage 4: Zero-steady-state-allocation topological hierarchy transform propagator (`ENT-006`).
#[derive(Debug, Default)]
pub struct HierarchyPropagateSystem {
    pub(crate) scratch: std::sync::Mutex<HierarchyScratch>,
}

impl Clone for HierarchyPropagateSystem {
    fn clone(&self) -> Self {
        Self::new()
    }
}

impl HierarchyPropagateSystem {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            scratch: std::sync::Mutex::new(HierarchyScratch {
                stack: Vec::new(),
                resolved_words: Vec::new(),
                on_stack_words: Vec::new(),
                resolved_transforms: Vec::new(),
            }),
        }
    }
}

impl DeterministicSystem for HierarchyPropagateSystem {
    fn name(&self) -> &'static str {
        "HierarchyPropagateSystem"
    }

    fn run(&mut self, world: &mut World, _fixed_dt: f32) {
        let scratch = match self.scratch.get_mut() {
            Ok(s) => s,
            Err(poisoned) => poisoned.into_inner(),
        };
        let _ = world.propagate_hierarchy_with_scratch(
            &mut scratch.stack,
            &mut scratch.resolved_words,
            &mut scratch.on_stack_words,
        );
    }
}
