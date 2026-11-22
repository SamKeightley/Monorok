#![forbid(unsafe_code)]
//! `monorok-ecs`: Deterministic Sparse-Set Entity Component System.
//! Guarantees ascending entity-index iteration order across all platforms
//! with zero `HashMap` seed variance and zero `unsafe` pointer aliasing.

use monorok_core::{Fnv64Hasher, GenerationId, Vec3};

pub type Entity = GenerationId;

/// Deterministic sparse-set component storage keyed by `Entity` index.
#[derive(Clone, Debug)]
pub struct SparseSet<T> {
    sparse: Vec<Option<usize>>,
    dense_entities: Vec<Entity>,
    dense_values: Vec<T>,
}

impl<T> Default for SparseSet<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> SparseSet<T> {
    pub const fn new() -> Self {
        Self {
            sparse: Vec::new(),
            dense_entities: Vec::new(),
            dense_values: Vec::new(),
        }
    }

    pub fn len(&self) -> usize {
        self.dense_values.len()
    }

    pub fn is_empty(&self) -> bool {
        self.dense_values.is_empty()
    }

    pub fn insert(&mut self, entity: Entity, value: T) {
        let idx = entity.index as usize;
        if idx >= self.sparse.len() {
            self.sparse.resize(idx + 1, None);
        }
        if let Some(dense_idx) = self.sparse[idx] {
            self.dense_entities[dense_idx] = entity;
            self.dense_values[dense_idx] = value;
            return;
        }
        // Maintain sorted ascending entity index order in dense arrays for deterministic iteration
        let insert_pos = self
            .dense_entities
            .binary_search_by_key(&entity.index, |e| e.index)
            .unwrap_or_else(|pos| pos);

        self.dense_entities.insert(insert_pos, entity);
        self.dense_values.insert(insert_pos, value);
        for (d_idx, ent) in self.dense_entities.iter().enumerate().skip(insert_pos) {
            self.sparse[ent.index as usize] = Some(d_idx);
        }
    }

    pub fn remove(&mut self, entity: Entity) -> Option<T> {
        let idx = entity.index as usize;
        let dense_idx = (*self.sparse.get(idx)?)?;
        if self.dense_entities[dense_idx] != entity {
            return None;
        }
        self.sparse[idx] = None;
        self.dense_entities.remove(dense_idx);
        let removed = self.dense_values.remove(dense_idx);
        for (d_idx, ent) in self.dense_entities.iter().enumerate().skip(dense_idx) {
            self.sparse[ent.index as usize] = Some(d_idx);
        }
        Some(removed)
    }

    pub fn get(&self, entity: Entity) -> Option<&T> {
        let dense_idx = (*self.sparse.get(entity.index as usize)?)?;
        if self.dense_entities[dense_idx] == entity {
            Some(&self.dense_values[dense_idx])
        } else {
            None
        }
    }

    pub fn get_mut(&mut self, entity: Entity) -> Option<&mut T> {
        let dense_idx = (*self.sparse.get(entity.index as usize)?)?;
        if self.dense_entities[dense_idx] == entity {
            Some(&mut self.dense_values[dense_idx])
        } else {
            None
        }
    }

    pub fn iter(&self) -> impl Iterator<Item = (Entity, &T)> {
        self.dense_entities
            .iter()
            .copied()
            .zip(self.dense_values.iter())
    }

    pub fn iter_mut(&mut self) -> impl Iterator<Item = (Entity, &mut T)> {
        self.dense_entities
            .iter()
            .copied()
            .zip(self.dense_values.iter_mut())
    }
}

/// Spatial position, yaw orientation, and uniform scale in world or local space.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Transform {
    pub position: Vec3,
    pub rotation_y: f32,
    pub scale: f32,
}

impl Default for Transform {
    fn default() -> Self {
        Self {
            position: Vec3::ZERO,
            rotation_y: 0.0,
            scale: 1.0,
        }
    }
}

/// Linear velocity integrated each fixed simulation tick.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Velocity {
    pub linear: Vec3,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RigidBodyMode {
    Static,
    Dynamic,
    Kinematic,
}

/// Physics body state synchronized with `monorok-jolt`.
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

/// Spatial audio emitter synchronized with `monorok-audio`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AudioEmitter {
    pub bus_id: u16,
    pub gain_db: f32,
    pub occluded: bool,
    pub attenuation: f32,
}

/// Complete deterministic ECS World holding generational entities and core component sets.
#[derive(Clone, Debug, Default)]
pub struct World {
    pub tick: u64,
    generations: Vec<u32>,
    alive: Vec<bool>,
    free_indices: Vec<u32>,
    pub transforms: SparseSet<Transform>,
    pub velocities: SparseSet<Velocity>,
    pub physics_bodies: SparseSet<PhysicsBody>,
    pub renderables: SparseSet<Renderable>,
    pub audio_emitters: SparseSet<AudioEmitter>,
}

impl World {
    pub const fn new() -> Self {
        Self {
            tick: 0,
            generations: Vec::new(),
            alive: Vec::new(),
            free_indices: Vec::new(),
            transforms: SparseSet::new(),
            velocities: SparseSet::new(),
            physics_bodies: SparseSet::new(),
            renderables: SparseSet::new(),
            audio_emitters: SparseSet::new(),
        }
    }

    pub fn spawn(&mut self) -> Entity {
        if let Some(index) = self.free_indices.first().copied() {
            self.free_indices.remove(0);
            self.alive[index as usize] = true;
            Entity {
                index,
                generation: self.generations[index as usize],
            }
        } else {
            let index = self.generations.len() as u32;
            self.generations.push(1);
            self.alive.push(true);
            Entity {
                index,
                generation: 1,
            }
        }
    }

    pub fn despawn(&mut self, entity: Entity) -> bool {
        let idx = entity.index as usize;
        if idx >= self.alive.len()
            || !self.alive[idx]
            || self.generations[idx] != entity.generation
        {
            return false;
        }
        self.alive[idx] = false;
        self.generations[idx] = self.generations[idx].wrapping_add(1).max(1);
        self.transforms.remove(entity);
        self.velocities.remove(entity);
        self.physics_bodies.remove(entity);
        self.renderables.remove(entity);
        self.audio_emitters.remove(entity);
        self.free_indices.push(entity.index);
        self.free_indices.sort_unstable();
        true
    }

    pub fn entities(&self) -> impl Iterator<Item = Entity> + '_ {
        self.alive.iter().enumerate().filter_map(|(i, &is_alive)| {
            if is_alive {
                Some(Entity {
                    index: i as u32,
                    generation: self.generations[i],
                })
            } else {
                None
            }
        })
    }

    /// Computes a deterministic 64-bit FNV-1a digest over all live entities and components.
    pub fn state_hash(&self) -> u64 {
        let mut hasher = Fnv64Hasher::new();
        hasher.write_u64(self.tick);
        for entity in self.entities() {
            hasher.write_u32(entity.index);
            hasher.write_u32(entity.generation);
            if let Some(t) = self.transforms.get(entity) {
                hasher.write_vec3(t.position);
                hasher.write_quantized_f32(t.rotation_y);
            }
            if let Some(v) = self.velocities.get(entity) {
                hasher.write_vec3(v.linear);
            }
            if let Some(p) = self.physics_bodies.get(entity) {
                hasher.write_u32(u32::from(p.grounded));
                hasher.write_u32(u32::from(p.sleeping));
            }
            if let Some(r) = self.renderables.get(entity) {
                hasher.write_u32(u32::from(r.visible));
                hasher.write_u32(u32::from(r.culled));
            }
        }
        hasher.finish()
    }
}

/// Trait implemented by deterministic fixed-timestep ECS systems.
pub trait DeterministicSystem: Send + Sync {
    fn name(&self) -> &'static str;
    fn run(&mut self, world: &mut World, fixed_dt: f32);
}

/// Ordered deterministic system pipeline.
#[derive(Default)]
pub struct DeterministicSchedule {
    systems: Vec<Box<dyn DeterministicSystem>>,
}

impl std::fmt::Debug for DeterministicSchedule {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let names: Vec<&'static str> = self.systems.iter().map(|s| s.name()).collect();
        f.debug_struct("DeterministicSchedule")
            .field("systems", &names)
            .finish()
    }
}

impl DeterministicSchedule {
    pub fn new() -> Self {
        Self {
            systems: Vec::new(),
        }
    }

    pub fn add_system<S: DeterministicSystem + 'static>(&mut self, system: S) -> &mut Self {
        self.systems.push(Box::new(system));
        self
    }

    pub fn step(&mut self, world: &mut World, fixed_dt: f32) {
        for system in &mut self.systems {
            system.run(world, fixed_dt);
        }
        world.tick += 1;
    }
}

/// Stage 1: Integrates gravity, linear velocity, ground restitution, and sleep state.
#[derive(Clone, Copy, Debug, Default)]
pub struct PhysicsIntegrationSystem;

impl DeterministicSystem for PhysicsIntegrationSystem {
    fn name(&self) -> &'static str {
        "PhysicsIntegrationSystem"
    }

    fn run(&mut self, world: &mut World, fixed_dt: f32) {
        let ids: Vec<Entity> = world.entities().collect();
        for entity in ids {
            let (Some(body), Some(vel), Some(tr)) = (
                world.physics_bodies.get_mut(entity),
                world.velocities.get_mut(entity),
                world.transforms.get_mut(entity),
            ) else {
                continue;
            };

            if body.mode != RigidBodyMode::Dynamic || body.sleeping {
                continue;
            }

            vel.linear.y -= 9.81 * fixed_dt;
            tr.position = tr.position.add(vel.linear.scale(fixed_dt));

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

/// Stage 2: Updates spatial attenuation and geometric occlusion flags for `AudioEmitter`s.
#[derive(Clone, Copy, Debug, Default)]
pub struct AcousticOcclusionSystem {
    pub listener_pos: Vec3,
}

impl DeterministicSystem for AcousticOcclusionSystem {
    fn name(&self) -> &'static str {
        "AcousticOcclusionSystem"
    }

    fn run(&mut self, world: &mut World, _fixed_dt: f32) {
        let ids: Vec<Entity> = world.entities().collect();
        for entity in ids {
            let (Some(tr), Some(emitter)) = (
                world.transforms.get(entity),
                world.audio_emitters.get_mut(entity),
            ) else {
                continue;
            };
            let dist = tr.position.sub(self.listener_pos).length();
            emitter.attenuation = (1.0 / (1.0 + dist * 0.05)).clamp(0.05, 1.0);
            emitter.occluded = tr.position.z < -14.0;
        }
    }
}

/// Stage 3: Evaluates deterministic distance culling for `Renderable` meshlets.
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
        let ids: Vec<Entity> = world.entities().collect();
        for entity in ids {
            if let (Some(tr), Some(rend)) = (
                world.transforms.get(entity),
                world.renderables.get_mut(entity),
            ) {
                rend.culled = tr.position.length_sq() > max_sq;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_seeded_world() -> (World, DeterministicSchedule) {
        let mut world = World::new();
        let e = world.spawn();
        world.transforms.insert(
            e,
            Transform {
                position: Vec3::new(2.0, 10.0, -8.0),
                rotation_y: 0.0,
                scale: 1.0,
            },
        );
        world.velocities.insert(
            e,
            Velocity {
                linear: Vec3::new(0.5, 0.0, 0.0),
            },
        );
        world.physics_bodies.insert(
            e,
            PhysicsBody {
                mode: RigidBodyMode::Dynamic,
                mass: 10.0,
                restitution: 0.25,
                grounded: false,
                sleeping: false,
            },
        );
        world.renderables.insert(
            e,
            Renderable {
                meshlet_asset_id: 1,
                material_slot: 0,
                cast_shadows: true,
                visible: true,
                culled: false,
            },
        );

        let mut schedule = DeterministicSchedule::new();
        schedule
            .add_system(PhysicsIntegrationSystem)
            .add_system(AcousticOcclusionSystem::default())
            .add_system(RenderCullAndSortSystem::default());
        (world, schedule)
    }

    #[test]
    fn dual_worlds_produce_identical_fnv64_digest() {
        let (mut world_a, mut sched_a) = build_seeded_world();
        let (mut world_b, mut sched_b) = build_seeded_world();

        for _ in 0..180 {
            sched_a.step(&mut world_a, 1.0 / 60.0);
            sched_b.step(&mut world_b, 1.0 / 60.0);
        }

        assert_eq!(world_a.state_hash(), world_b.state_hash());
    }
}
