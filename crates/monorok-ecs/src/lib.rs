#![forbid(unsafe_code)]
//! `monorok-ecs`: Deterministic Entity Component System with object-like `EntityView` handles,
//! change-tracked contiguous component columns, extensible custom `Component` storage,
//! deferred `CommandBuffer` sync points (`ENT-004`), component reflection (`ENT-005`),
//! parent-child hierarchy components (`ENT-006`), and canonical frame schedules (`API-006`).

pub mod commands;
pub mod components;
pub mod entity;
pub mod epistemic;
pub mod parallel_schedule;
pub mod perceptual_lod;
pub mod resources_events;
pub mod schedule;
pub mod world;

pub use commands::CommandBuffer;
pub use components::{
    ArchetypeMask, AudioEmitter, Children, ComponentMeta, FieldMeta, LocalTransform, Parent,
    PhysicsBody, PointLight, PreviousTransform, ReflectedFieldKind, ReflectionRegistry, Renderable,
    RigidBodyMode, SpotLight, Transform, Velocity, WindShear,
};
pub use entity::{
    query_join_2, query_join_2_mut, query_join_3, Component, Entity, SparseSet,
    SparseSetOrderedIter,
};
pub use epistemic::{
    BeliefEntityRecord, EpistemicBeliefWorld, EpistemicSurpriseEvent, EpistemicSurpriseKind,
    SubjectiveRenderState,
};
pub use parallel_schedule::{
    ArchetypeStorage, ArchetypeTable, EcsColumnId, ParallelWaveDelta, ParallelWaveSchedule,
    ParallelWaveSystem,
};
pub use perceptual_lod::{
    PerceptualAttentionSignal, PerceptualLodConfig, PerceptualLodScheduler,
    PerceptualScheduleStats, PerceptualSimTier,
};
pub use resources_events::{ArchetypeFilter, Event, EventBus, Events, Resource, ResourceStore};
pub use schedule::{
    AcousticOcclusionSystem, CapturePreviousTransformSystem, DeterministicSchedule,
    DeterministicSystem, FrameSchedule, HierarchyPropagateSystem, PhysicsIntegrationSystem,
    RenderCullAndSortSystem, ScheduleStage,
};
pub use world::{EntityView, World, WorldSnapshot};

#[cfg(test)]
mod tests;
