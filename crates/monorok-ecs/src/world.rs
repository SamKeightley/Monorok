//! Deterministic ECS `World`, object-like `EntityView`, bitset filtered queries,
//! and Play-in-Editor `WorldSnapshot` capture/restore (`ENT-002`, `TOOL-004`).

use std::any::TypeId;
use std::cmp::Reverse;
use std::collections::{BTreeMap, BinaryHeap};

use monorok_core::{Fnv64Hasher, JobPool, Quat, StableId, Vec3};

use crate::components::{
    ArchetypeMask, AudioEmitter, Children, LocalTransform, Parent, PhysicsBody, PointLight,
    PreviousTransform, ReflectionRegistry, Renderable, SpotLight, Transform, Velocity,
};
use crate::entity::{Component, Entity, ErasedColumn, SparseSet};
use crate::resources_events::{ArchetypeFilter, Event, EventBus, Events, Resource, ResourceStore};

/// Object-like read-only entity view (`DESIGN.md` §6.1, `ENT-002`, `API-003`).
#[derive(Clone, Copy, Debug)]
pub struct EntityView<'w> {
    entity: Entity,
    world: &'w World,
}

impl<'w> EntityView<'w> {
    #[must_use]
    pub const fn id(self) -> Entity {
        self.entity
    }

    #[must_use]
    pub fn transform(self) -> Option<&'w Transform> {
        self.world.transforms.get(self.entity)
    }

    #[must_use]
    pub fn local_transform(self) -> Option<&'w LocalTransform> {
        self.world.local_transforms.get(self.entity)
    }

    #[must_use]
    pub fn position(self) -> Vec3 {
        self.transform().map_or(Vec3::ZERO, |t| t.position)
    }

    #[must_use]
    pub fn forward(self) -> Vec3 {
        self.transform().map_or(Vec3::NEG_Z, Transform::forward)
    }

    #[must_use]
    pub fn velocity(self) -> Option<&'w Velocity> {
        self.world.velocities.get(self.entity)
    }

    #[must_use]
    pub fn is_grounded(self) -> bool {
        self.world
            .physics_bodies
            .get(self.entity)
            .is_some_and(|b| b.grounded)
    }

    #[must_use]
    pub fn custom<T: Component>(self) -> Option<&'w T> {
        self.world.get_custom::<T>(self.entity)
    }

    #[must_use]
    pub fn get<T: Component>(self) -> Option<&'w T> {
        self.world.get_custom::<T>(self.entity)
    }

    #[must_use]
    pub fn contains<T: Component>(self) -> bool {
        self.world.contains_custom::<T>(self.entity)
    }
}

// ============================================================================
// ECS World & Deferred `CommandBuffer` (`ENT-004`, `HND-004`)
// ============================================================================

/// Complete deterministic ECS World holding generational entities, built-in hot columns,
/// extensible custom component sets, stable IDs, and reflection metadata.
#[derive(Debug, Default)]
pub struct World {
    pub tick: u64,
    generations: Vec<u32>,
    alive: Vec<bool>,
    free_indices: BinaryHeap<Reverse<u32>>,
    live_count: usize,
    pub(crate) stable_ids: BTreeMap<StableId, Entity>,
    pub(crate) entity_stable_ids: SparseSet<StableId>,
    pub transforms: SparseSet<Transform>,
    pub local_transforms: SparseSet<LocalTransform>,
    pub previous_transforms: SparseSet<PreviousTransform>,
    pub world_positions_64: SparseSet<monorok_core::WorldPos64>,
    pub velocities: SparseSet<Velocity>,
    pub physics_bodies: SparseSet<PhysicsBody>,
    pub renderables: SparseSet<Renderable>,
    pub audio_emitters: SparseSet<AudioEmitter>,
    pub point_lights: SparseSet<PointLight>,
    pub spot_lights: SparseSet<SpotLight>,
    pub parents: SparseSet<Parent>,
    pub children: SparseSet<Children>,
    custom_columns: BTreeMap<TypeId, Box<dyn ErasedColumn>>,
    pub resources: ResourceStore,
    pub events: EventBus,
    pub reflection: ReflectionRegistry,
}

impl World {
    #[must_use]
    pub fn new() -> Self {
        Self {
            reflection: ReflectionRegistry::with_builtins(),
            ..Self::default()
        }
    }

    #[must_use]
    pub const fn entity_count(&self) -> usize {
        self.live_count
    }

    #[must_use]
    pub fn is_alive(&self, entity: Entity) -> bool {
        let idx = entity.index as usize;
        idx < self.alive.len() && self.alive[idx] && self.generations[idx] == entity.generation
    }

    /// Returns the object-like [`EntityView`] surface if `entity` is alive (`ENT-002`).
    #[must_use]
    pub fn entity(&self, entity: Entity) -> Option<EntityView<'_>> {
        self.is_alive(entity).then_some(EntityView {
            entity,
            world: self,
        })
    }

    pub fn spawn(&mut self) -> Entity {
        self.live_count += 1;
        if let Some(Reverse(index)) = self.free_indices.pop() {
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

    /// Spawns an entity bound to a persistent [`StableId`] for scene/save-game lookup (`HND-004`).
    pub fn spawn_with_stable_id(&mut self, stable_id: StableId) -> Entity {
        let entity = self.spawn();
        if let Some(prev_owner) = self.stable_ids.insert(stable_id, entity) {
            if prev_owner != entity {
                self.entity_stable_ids.remove(prev_owner);
            }
        }
        self.entity_stable_ids
            .insert_tracked(entity, stable_id, self.tick);
        entity
    }

    #[must_use]
    pub fn resolve_stable_id(&self, stable_id: StableId) -> Option<Entity> {
        self.stable_ids
            .get(&stable_id)
            .copied()
            .filter(|&e| self.is_alive(e))
    }

    pub fn despawn(&mut self, entity: Entity) -> bool {
        let idx = entity.index as usize;
        if !self.is_alive(entity) {
            return false;
        }
        self.alive[idx] = false;
        self.generations[idx] = self.generations[idx].wrapping_add(1).max(1);
        self.live_count -= 1;

        if let Some(stable_id) = self.entity_stable_ids.remove(entity) {
            if self.stable_ids.get(&stable_id) == Some(&entity) {
                self.stable_ids.remove(&stable_id);
            }
        }
        if let Some(Parent(parent_entity)) = self.parents.remove(entity) {
            if let Some(Children(siblings)) = self.children.get_mut(parent_entity) {
                siblings.retain(|&c| c != entity);
            }
        }
        if let Some(Children(kids)) = self.children.remove(entity) {
            for kid in kids {
                self.parents.remove(kid);
            }
        }

        self.transforms.remove(entity);
        self.local_transforms.remove(entity);
        self.previous_transforms.remove(entity);
        self.world_positions_64.remove(entity);
        self.velocities.remove(entity);
        self.physics_bodies.remove(entity);
        self.renderables.remove(entity);
        self.audio_emitters.remove(entity);
        self.point_lights.remove(entity);
        self.spot_lights.remove(entity);
        for col in self.custom_columns.values_mut() {
            col.remove_entity(entity);
        }

        self.free_indices.push(Reverse(entity.index));
        true
    }

    /// Attaches `child` under `parent` in the ECS hierarchy (`ENT-006`), rejecting self-cycles and
    /// multi-hop ancestor cycles.
    pub fn set_parent(&mut self, child: Entity, parent: Entity) -> bool {
        if child == parent || !self.is_alive(child) || !self.is_alive(parent) {
            return false;
        }
        let mut anc = Some(parent);
        let mut hops = 0usize;
        let max_hops = self.generations.len().max(1);
        while let Some(cur) = anc {
            if cur == child || hops > max_hops {
                return false;
            }
            hops += 1;
            anc = self.parents.get(cur).map(|p| p.0);
        }
        if let Some(Parent(old_parent)) = self.parents.get(child).copied() {
            if let Some(Children(list)) = self.children.get_mut(old_parent) {
                list.retain(|&c| c != child);
            }
        }
        self.parents
            .insert_tracked(child, Parent(parent), self.tick);
        if let Some(Children(list)) = self.children.get_mut_tracked(parent, self.tick) {
            if !list.contains(&child) {
                list.push(child);
            }
        } else {
            self.children
                .insert_tracked(parent, Children(vec![child]), self.tick);
        }
        true
    }

    /// Cascades [`Parent`] * [`LocalTransform`] into world [`Transform`] across arbitrary hierarchy
    /// depths in topological ancestor-first order (`ENT-006`).
    pub fn propagate_hierarchy(&mut self) -> usize {
        let mut stack = Vec::new();
        let mut resolved = Vec::new();
        let mut on_stack = Vec::new();
        self.propagate_hierarchy_with_scratch(&mut stack, &mut resolved, &mut on_stack)
    }

    /// Zero-steady-state-allocation variant of [`Self::propagate_hierarchy`] reusing caller scratch.
    pub fn propagate_hierarchy_with_scratch(
        &mut self,
        stack: &mut Vec<Entity>,
        resolved_words: &mut Vec<u64>,
        on_stack_words: &mut Vec<u64>,
    ) -> usize {
        let word_count = self.generations.len().div_ceil(64);
        resolved_words.clear();
        resolved_words.resize(word_count, 0);
        on_stack_words.clear();
        on_stack_words.resize(word_count, 0);
        stack.clear();

        let tick = self.tick;
        let mut propagated = 0usize;
        let local_count = self.local_transforms.len();
        for dense_idx in 0..local_count {
            let leaf = self.local_transforms.entities()[dense_idx];
            if !self.is_alive(leaf) {
                continue;
            }
            let lw = (leaf.index as usize) >> 6;
            let lb = 1u64 << (leaf.index & 63);
            if lw < resolved_words.len() && (resolved_words[lw] & lb) != 0 {
                continue;
            }

            stack.clear();
            let mut cur = leaf;
            while self.is_alive(cur) {
                let w = (cur.index as usize) >> 6;
                let b = 1u64 << (cur.index & 63);
                if w >= resolved_words.len() || (resolved_words[w] & b) != 0 {
                    break;
                }
                if (on_stack_words[w] & b) != 0 {
                    // Cycle detected in manually mutated `parents` column; break safely.
                    break;
                }
                on_stack_words[w] |= b;
                stack.push(cur);
                if let Some(Parent(p)) = self.parents.get(cur).copied() {
                    if self.is_alive(p) {
                        cur = p;
                        continue;
                    }
                }
                break;
            }

            while let Some(node) = stack.pop() {
                let w = (node.index as usize) >> 6;
                let b = 1u64 << (node.index & 63);
                if w < on_stack_words.len() {
                    on_stack_words[w] &= !b;
                    resolved_words[w] |= b;
                }
                if let Some(Parent(p)) = self.parents.get(node).copied() {
                    if self.is_alive(p) {
                        if let Some(&LocalTransform(local)) = self.local_transforms.get(node) {
                            let parent_world = self
                                .transforms
                                .get(p)
                                .copied()
                                .unwrap_or(Transform::IDENTITY);
                            let world_tr = parent_world.mul_transform(&local);
                            if let Some(slot) = self.transforms.get_mut_tracked(node, tick) {
                                *slot = world_tr;
                            } else {
                                self.transforms.insert_tracked(node, world_tr, tick);
                            }
                            propagated += 1;
                        }
                        continue;
                    }
                }
                // Parentless `LocalTransform` is the world pose. Physics-driven roots omit
                // `LocalTransform`, so their `Transform` is left alone.
                if let Some(&LocalTransform(local)) = self.local_transforms.get(node) {
                    if let Some(slot) = self.transforms.get_mut_tracked(node, tick) {
                        *slot = local;
                    } else {
                        self.transforms.insert_tracked(node, local, tick);
                    }
                    propagated += 1;
                }
            }
        }
        propagated
    }

    /// Inserts an arbitrary user-defined component `T` on `entity`.
    pub fn insert_custom<T: Component>(&mut self, entity: Entity, component: T) {
        if !self.is_alive(entity) {
            return;
        }
        let tick = self.tick;
        let col = self
            .custom_columns
            .entry(TypeId::of::<T>())
            .or_insert_with(|| Box::new(SparseSet::<T>::new()));
        if let Some(typed) = col.as_any_mut().downcast_mut::<SparseSet<T>>() {
            typed.insert_tracked(entity, component, tick);
        }
    }

    #[must_use]
    pub fn get_custom<T: Component>(&self, entity: Entity) -> Option<&T> {
        let col = self.custom_columns.get(&TypeId::of::<T>())?;
        col.as_any().downcast_ref::<SparseSet<T>>()?.get(entity)
    }

    #[must_use]
    pub fn get_custom_mut<T: Component>(&mut self, entity: Entity) -> Option<&mut T> {
        let tick = self.tick;
        let col = self.custom_columns.get_mut(&TypeId::of::<T>())?;
        col.as_any_mut()
            .downcast_mut::<SparseSet<T>>()?
            .get_mut_tracked(entity, tick)
    }

    #[must_use]
    pub fn custom_column<T: Component>(&self) -> Option<&SparseSet<T>> {
        self.custom_columns
            .get(&TypeId::of::<T>())?
            .as_any()
            .downcast_ref::<SparseSet<T>>()
    }

    #[must_use]
    pub fn custom_column_mut<T: Component>(&mut self) -> Option<&mut SparseSet<T>> {
        self.custom_columns
            .get_mut(&TypeId::of::<T>())?
            .as_any_mut()
            .downcast_mut::<SparseSet<T>>()
    }

    #[must_use]
    pub fn contains_custom<T: Component>(&self, entity: Entity) -> bool {
        self.get_custom::<T>(entity).is_some()
    }

    /// Removes and returns custom component `T` from `entity`, if present.
    pub fn remove_custom<T: Component>(&mut self, entity: Entity) -> Option<T> {
        let col = self.custom_columns.get_mut(&TypeId::of::<T>())?;
        col.as_any_mut()
            .downcast_mut::<SparseSet<T>>()?
            .remove(entity)
    }

    /// Despawns all entities and resets entity allocator indices while preserving singleton
    /// resources and registered reflection metadata.
    pub fn clear_entities(&mut self) {
        self.generations.clear();
        self.alive.clear();
        self.free_indices.clear();
        self.live_count = 0;
        self.stable_ids.clear();
        self.entity_stable_ids = SparseSet::new();
        self.transforms = SparseSet::new();
        self.local_transforms = SparseSet::new();
        self.previous_transforms = SparseSet::new();
        self.world_positions_64 = SparseSet::new();
        self.velocities = SparseSet::new();
        self.physics_bodies = SparseSet::new();
        self.renderables = SparseSet::new();
        self.audio_emitters = SparseSet::new();
        self.point_lights = SparseSet::new();
        self.spot_lights = SparseSet::new();
        self.parents = SparseSet::new();
        self.children = SparseSet::new();
        self.custom_columns.clear();
    }

    /// Computes interpolated visual transform for `entity` at `alpha` in `[0.0, 1.0]` (`PHY-003`).
    #[must_use]
    pub fn interpolated_transform(&self, entity: Entity, alpha: f32) -> Option<Transform> {
        let curr = self.transforms.get(entity)?;
        if let Some(PreviousTransform(prev)) = self.previous_transforms.get(entity) {
            Some(prev.interpolate(curr, alpha))
        } else {
            Some(*curr)
        }
    }

    /// Groups live entities by their built-in [`ArchetypeMask`] counts for diagnostics (`ENT-001`).
    #[must_use]
    pub fn entity_archetype_mask(&self, entity: Entity) -> ArchetypeMask {
        let mut bits = 0u16;
        if self.transforms.contains(entity) {
            bits |= ArchetypeMask::TRANSFORM;
        }
        if self.velocities.contains(entity) {
            bits |= ArchetypeMask::VELOCITY;
        }
        if self.physics_bodies.contains(entity) {
            bits |= ArchetypeMask::PHYSICS;
        }
        if self.renderables.contains(entity) {
            bits |= ArchetypeMask::RENDERABLE;
        }
        if self.audio_emitters.contains(entity) {
            bits |= ArchetypeMask::AUDIO;
        }
        if self.point_lights.contains(entity) || self.spot_lights.contains(entity) {
            bits |= ArchetypeMask::LIGHT;
        }
        if self.parents.contains(entity)
            || self.children.contains(entity)
            || self.local_transforms.contains(entity)
        {
            bits |= ArchetypeMask::HIERARCHY;
        }
        if self
            .custom_columns
            .values()
            .any(|col| col.contains_entity(entity))
        {
            bits |= ArchetypeMask::CUSTOM;
        }
        ArchetypeMask(bits)
    }

    /// Groups live entities by their built-in [`ArchetypeMask`] counts for diagnostics (`ENT-001`).
    #[must_use]
    pub fn archetype_counts(&self) -> BTreeMap<ArchetypeMask, usize> {
        let mut counts = BTreeMap::new();
        for entity in self.entities() {
            *counts
                .entry(self.entity_archetype_mask(entity))
                .or_insert(0) += 1;
        }
        counts
    }

    /// Iterates live entities matching `filter` (`With` / `Without` component masks, `ENT-010`)
    /// in canonical ascending `Entity.index` order via 64-bit `presence_words` bitset intersection.
    pub fn query_filtered(&self, filter: ArchetypeFilter) -> impl Iterator<Item = Entity> + '_ {
        let mut word_count = if (filter.with_mask & filter.without_mask) != 0 {
            0
        } else {
            self.alive.len().div_ceil(64)
        };
        let with = filter.with_mask;
        if word_count > 0 && with != 0 {
            if (with & ArchetypeMask::TRANSFORM) != 0 {
                word_count = word_count.min(self.transforms.presence_words().len());
            }
            if (with & ArchetypeMask::VELOCITY) != 0 {
                word_count = word_count.min(self.velocities.presence_words().len());
            }
            if (with & ArchetypeMask::PHYSICS) != 0 {
                word_count = word_count.min(self.physics_bodies.presence_words().len());
            }
            if (with & ArchetypeMask::RENDERABLE) != 0 {
                word_count = word_count.min(self.renderables.presence_words().len());
            }
            if (with & ArchetypeMask::AUDIO) != 0 {
                word_count = word_count.min(self.audio_emitters.presence_words().len());
            }
            if (with & ArchetypeMask::LIGHT) != 0 {
                let lw = self
                    .point_lights
                    .presence_words()
                    .len()
                    .max(self.spot_lights.presence_words().len());
                word_count = word_count.min(lw);
            }
            if (with & ArchetypeMask::HIERARCHY) != 0 {
                let hw = self
                    .parents
                    .presence_words()
                    .len()
                    .max(self.children.presence_words().len())
                    .max(self.local_transforms.presence_words().len());
                word_count = word_count.min(hw);
            }
            if (with & ArchetypeMask::CUSTOM) != 0 && self.custom_columns.is_empty() {
                word_count = 0;
            }
        }
        let mut iter = FilteredEntityIter {
            world: self,
            filter,
            word_idx: 0,
            word_count,
            current_bits: 0,
        };
        if word_count > 0 {
            iter.current_bits = iter.compute_word(0);
        }
        iter
    }

    #[inline]
    fn presence_word_for_mask_bit(&self, bit: u16, w: usize) -> u64 {
        let word_at = |words: &[u64]| words.get(w).copied().unwrap_or(0);
        match bit {
            ArchetypeMask::TRANSFORM => word_at(self.transforms.presence_words()),
            ArchetypeMask::VELOCITY => word_at(self.velocities.presence_words()),
            ArchetypeMask::PHYSICS => word_at(self.physics_bodies.presence_words()),
            ArchetypeMask::RENDERABLE => word_at(self.renderables.presence_words()),
            ArchetypeMask::AUDIO => word_at(self.audio_emitters.presence_words()),
            ArchetypeMask::LIGHT => {
                word_at(self.point_lights.presence_words())
                    | word_at(self.spot_lights.presence_words())
            }
            ArchetypeMask::HIERARCHY => {
                word_at(self.parents.presence_words())
                    | word_at(self.children.presence_words())
                    | word_at(self.local_transforms.presence_words())
            }
            ArchetypeMask::CUSTOM => {
                let mut custom = 0u64;
                for col in self.custom_columns.values() {
                    custom |= col.presence_word(w);
                }
                custom
            }
            _ => 0,
        }
    }

    #[inline]
    fn entity_matches_filter_exact(&self, entity: Entity, filter: ArchetypeFilter) -> bool {
        let check_bit = |bit: u16| -> bool {
            match bit {
                ArchetypeMask::TRANSFORM => self.transforms.contains(entity),
                ArchetypeMask::VELOCITY => self.velocities.contains(entity),
                ArchetypeMask::PHYSICS => self.physics_bodies.contains(entity),
                ArchetypeMask::RENDERABLE => self.renderables.contains(entity),
                ArchetypeMask::AUDIO => self.audio_emitters.contains(entity),
                ArchetypeMask::LIGHT => {
                    self.point_lights.contains(entity) || self.spot_lights.contains(entity)
                }
                ArchetypeMask::HIERARCHY => {
                    self.parents.contains(entity)
                        || self.children.contains(entity)
                        || self.local_transforms.contains(entity)
                }
                ArchetypeMask::CUSTOM => self
                    .custom_columns
                    .values()
                    .any(|col| col.contains_entity(entity)),
                _ => false,
            }
        };
        let mut rem_with = filter.with_mask;
        while rem_with != 0 {
            let bit = 1u16 << rem_with.trailing_zeros();
            rem_with &= rem_with - 1;
            if !check_bit(bit) {
                return false;
            }
        }
        let mut rem_without = filter.without_mask;
        while rem_without != 0 {
            let bit = 1u16 << rem_without.trailing_zeros();
            rem_without &= rem_without - 1;
            if check_bit(bit) {
                return false;
            }
        }
        true
    }

    /// Zero-allocation 2-component query over arbitrary custom `Component` columns (`ENT-003`).
    pub fn query_custom_2<A: Component, B: Component>(
        &self,
    ) -> impl Iterator<Item = (Entity, &A, &B)> + '_ {
        let opt_a = self.custom_column::<A>();
        let opt_b = self.custom_column::<B>();
        opt_a.into_iter().flat_map(move |ca| {
            ca.iter()
                .filter_map(move |(e, a)| opt_b?.get(e).map(|b| (e, a, b)))
        })
    }

    /// Evaluates linear + angular velocity integration across `pool` worker threads in chunks of
    /// `chunk_size` and commits results in canonical entity-index order (`ENT-003`, `DET-004`).
    pub fn par_integrate_velocities(
        &mut self,
        pool: &JobPool,
        dt: f32,
        chunk_size: usize,
    ) -> usize {
        let vel_entities = self.velocities.entities();
        let vel_values = self.velocities.values();
        let transforms_ref = &self.transforms;

        let updates: Vec<Option<(Entity, Transform)>> =
            pool.parallel_map_deterministic(vel_entities, chunk_size.max(1), |idx, &entity| {
                let mut tr = *transforms_ref.get(entity)?;
                let vel = vel_values[idx];
                tr.position += vel.linear * dt;
                if vel.angular_y.abs() > 1e-6 {
                    tr.rotation =
                        (tr.rotation * Quat::from_rotation_y(vel.angular_y * dt)).normalize();
                }
                Some((entity, tr))
            });

        let tick = self.tick;
        let mut count = 0usize;
        for (entity, new_tr) in updates.into_iter().flatten() {
            if let Some(slot) = self.transforms.get_mut_tracked(entity, tick) {
                *slot = new_tr;
                count += 1;
            }
        }
        count
    }

    /// Inserts or overwrites a singleton resource `R` on `self` (`ENT-008`).
    pub fn insert_resource<R: Resource>(&mut self, resource: R) {
        self.resources.insert(resource);
    }

    /// Inserts `R::default()` if singleton resource `R` is not yet registered (`ENT-008`).
    pub fn init_resource<R: Resource + Default>(&mut self) {
        if self.resources.get::<R>().is_none() {
            self.resources.insert(R::default());
        }
    }

    #[must_use]
    pub fn resource<R: Resource>(&self) -> Option<&R> {
        self.resources.get::<R>()
    }

    #[must_use]
    pub fn get_resource<R: Resource>(&self) -> Option<&R> {
        self.resources.get::<R>()
    }

    #[must_use]
    pub fn resource_mut<R: Resource>(&mut self) -> Option<&mut R> {
        self.resources.get_mut::<R>()
    }

    #[must_use]
    pub fn get_resource_mut<R: Resource>(&mut self) -> Option<&mut R> {
        self.resources.get_mut::<R>()
    }

    pub fn remove_resource<R: Resource>(&mut self) -> Option<R> {
        self.resources.remove::<R>()
    }

    /// Emits a frame event `E` into the double-buffered [`EventBus`] (`ENT-008`).
    pub fn send_event<E: Event>(&mut self, event: E) {
        self.events.send(event);
    }

    /// Zero-allocation iterator over all active events of type `E` across the current and previous frame (`ENT-008`, `GEN-008`).
    pub fn read_events_iter<E: Event>(&self) -> impl Iterator<Item = &E> {
        self.events
            .channel::<E>()
            .into_iter()
            .flat_map(Events::iter)
    }

    /// Reads all active events of type `E` across the current and previous frame (`ENT-008`).
    #[must_use]
    pub fn read_events<E: Event>(&self) -> Vec<&E> {
        self.read_events_iter::<E>().collect()
    }

    /// Advances all double-buffered event channels at frame boundaries (`ENT-008`).
    pub fn swap_event_buffers(&mut self) {
        self.events.swap_all_buffers();
    }

    pub fn entities(&self) -> impl Iterator<Item = Entity> + '_ {
        self.alive
            .iter()
            .enumerate()
            .filter(|&(_, &is_alive)| is_alive)
            .map(|(i, _)| Entity {
                index: i as u32,
                generation: self.generations[i],
            })
    }

    /// Computes a deterministic 64-bit FNV-1a digest over all live entities and core components.
    #[must_use]
    pub fn state_hash(&self) -> u64 {
        let mut hasher = Fnv64Hasher::new();
        hasher.write_u64(self.tick);
        for entity in self.entities() {
            hasher.write_u32(entity.index);
            hasher.write_u32(entity.generation);
            if let Some(t) = self.transforms.get(entity) {
                hasher.write_vec3(t.position);
                hasher.write_quat(t.rotation);
                hasher.write_vec3(t.scale);
            }
            if let Some(wp) = self.world_positions_64.get(entity) {
                hasher.write_u64(wp.sector_x as u64);
                hasher.write_u64(wp.sector_y as u64);
                hasher.write_u64(wp.sector_z as u64);
                hasher.write_vec3(wp.local);
            }
            if let Some(v) = self.velocities.get(entity) {
                hasher.write_vec3(v.linear);
                hasher.write_quantized_f32(v.angular_y);
            }
            if let Some(p) = self.physics_bodies.get(entity) {
                hasher.write_u32(u32::from(p.grounded));
                hasher.write_u32(u32::from(p.sleeping));
            }
            if let Some(r) = self.renderables.get(entity) {
                hasher.write_u32(u32::from(r.visible));
                hasher.write_u32(u32::from(r.culled));
            }
            if let Some(pl) = self.point_lights.get(entity) {
                hasher.write_vec3(pl.color);
                hasher.write_quantized_f32(pl.intensity_lumens);
                hasher.write_quantized_f32(pl.range_m);
            }
            if let Some(sl) = self.spot_lights.get(entity) {
                hasher.write_vec3(sl.color);
                hasher.write_quantized_f32(sl.intensity_lumens);
                hasher.write_quantized_f32(sl.range_m);
            }
            if let Some(ae) = self.audio_emitters.get(entity) {
                hasher.write_u32(u32::from(ae.bus_id));
                hasher.write_quantized_f32(ae.gain_db);
                hasher.write_u32(u32::from(ae.occluded));
                hasher.write_quantized_f32(ae.attenuation);
            }
            if let Some(LocalTransform(local)) = self.local_transforms.get(entity) {
                hasher.write_vec3(local.position);
                hasher.write_quat(local.rotation);
                hasher.write_vec3(local.scale);
            }
            if let Some(Parent(parent)) = self.parents.get(entity) {
                hasher.write_u32(parent.index);
                hasher.write_u32(parent.generation);
            }
            if let Some(Children(kids)) = self.children.get(entity) {
                hasher.write_u32(kids.len() as u32);
                for child in kids {
                    hasher.write_u32(child.index);
                    hasher.write_u32(child.generation);
                }
            }
        }
        hasher.write_u64(self.custom_columns.len() as u64);
        let mut ordered_cols = Vec::with_capacity(self.custom_columns.len());
        for col in self.custom_columns.values() {
            ordered_cols.push(col.as_ref());
        }
        ordered_cols.sort_unstable_by_key(|col| col.type_name());
        for col in ordered_cols {
            hasher.write_str(col.type_name());
            col.contribute_state_hash(&mut hasher);
        }
        hasher.finish()
    }

    /// Captures an in-memory snapshot of all built-in ECS state for instant Play-in-Editor (`TOOL-004`).
    #[must_use]
    pub fn capture_snapshot(&self) -> WorldSnapshot {
        WorldSnapshot {
            tick: self.tick,
            generations: self.generations.clone(),
            alive: self.alive.clone(),
            free_indices: self.free_indices.iter().map(|r| r.0).collect(),
            live_count: self.live_count,
            stable_ids: self.stable_ids.clone(),
            entity_stable_ids: self.entity_stable_ids.clone(),
            transforms: self.transforms.clone(),
            local_transforms: self.local_transforms.clone(),
            previous_transforms: self.previous_transforms.clone(),
            world_positions_64: self.world_positions_64.clone(),
            velocities: self.velocities.clone(),
            physics_bodies: self.physics_bodies.clone(),
            renderables: self.renderables.clone(),
            audio_emitters: self.audio_emitters.clone(),
            point_lights: self.point_lights.clone(),
            spot_lights: self.spot_lights.clone(),
            parents: self.parents.clone(),
            children: self.children.clone(),
            custom_columns: self.custom_columns.clone(),
            reflection: self.reflection.clone(),
            resources: self.resources.clone(),
        }
    }

    /// Restores a previously captured [`WorldSnapshot`] in place, including all custom gameplay components (`TOOL-004`).
    pub fn restore_snapshot(&mut self, snap: WorldSnapshot) {
        self.tick = snap.tick;
        self.generations = snap.generations;
        self.alive = snap.alive;
        self.free_indices = snap.free_indices.into_iter().map(Reverse).collect();
        self.live_count = snap.live_count;
        self.stable_ids = snap.stable_ids;
        self.entity_stable_ids = snap.entity_stable_ids;
        self.transforms = snap.transforms;
        self.local_transforms = snap.local_transforms;
        self.previous_transforms = snap.previous_transforms;
        self.world_positions_64 = snap.world_positions_64;
        self.velocities = snap.velocities;
        self.physics_bodies = snap.physics_bodies;
        self.renderables = snap.renderables;
        self.audio_emitters = snap.audio_emitters;
        self.point_lights = snap.point_lights;
        self.spot_lights = snap.spot_lights;
        self.parents = snap.parents;
        self.children = snap.children;
        self.custom_columns = snap.custom_columns;
        self.reflection = snap.reflection;
        self.resources = snap.resources;
        self.events.clear_all();
    }

    /// Copies every built-in and custom component of `entity` from `src`, removing components `src` lacks.
    #[allow(clippy::too_many_lines)]
    pub fn copy_entity_state_from(&mut self, src: &World, entity: Entity) {
        let tick = self.tick;
        copy_column(&mut self.transforms, &src.transforms, entity, tick);
        copy_column(
            &mut self.local_transforms,
            &src.local_transforms,
            entity,
            tick,
        );
        copy_column(
            &mut self.previous_transforms,
            &src.previous_transforms,
            entity,
            tick,
        );
        copy_column(
            &mut self.world_positions_64,
            &src.world_positions_64,
            entity,
            tick,
        );
        copy_column(&mut self.velocities, &src.velocities, entity, tick);
        copy_column(&mut self.physics_bodies, &src.physics_bodies, entity, tick);
        copy_column(&mut self.renderables, &src.renderables, entity, tick);
        copy_column(&mut self.audio_emitters, &src.audio_emitters, entity, tick);
        copy_column(&mut self.point_lights, &src.point_lights, entity, tick);
        copy_column(&mut self.spot_lights, &src.spot_lights, entity, tick);
        // Reconcile `Parent` link and keep parent `Children` vectors bidirectionally consistent.
        let old_parent = self.parents.get(entity).copied().map(|p| p.0);
        let new_parent = src
            .parents
            .get(entity)
            .copied()
            .map(|p| p.0)
            .filter(|&p| p != entity && self.is_alive(p));
        if old_parent != new_parent {
            if let Some(op) = old_parent {
                if let Some(Children(siblings)) = self.children.get_mut(op) {
                    siblings.retain(|&c| c != entity);
                }
            }
            if let Some(np) = new_parent {
                self.parents.insert_tracked(entity, Parent(np), tick);
                if let Some(Children(siblings)) = self.children.get_mut_tracked(np, tick) {
                    if !siblings.contains(&entity) {
                        siblings.push(entity);
                    }
                } else {
                    self.children
                        .insert_tracked(np, Children(vec![entity]), tick);
                }
            } else {
                self.parents.remove(entity);
            }
        }

        // Reconcile `Children` list and keep each child's `Parent` link bidirectionally consistent.
        let old_kids = self.children.get(entity).map(|c| c.0.clone());
        let new_kids: Option<Vec<Entity>> = src.children.get(entity).map(|c| {
            c.0.iter()
                .copied()
                .filter(|&k| k != entity && self.is_alive(k))
                .collect()
        });
        if let Some(prev_list) = old_kids {
            for old_kid in prev_list {
                let still_child = new_kids
                    .as_ref()
                    .is_some_and(|list| list.contains(&old_kid));
                if !still_child && self.parents.get(old_kid) == Some(&Parent(entity)) {
                    self.parents.remove(old_kid);
                }
            }
        }
        if let Some(kids) = new_kids {
            for &kid in &kids {
                if let Some(Parent(prev_p)) = self.parents.get(kid).copied() {
                    if prev_p != entity {
                        if let Some(Children(siblings)) = self.children.get_mut(prev_p) {
                            siblings.retain(|&c| c != kid);
                        }
                    }
                }
                self.parents.insert_tracked(kid, Parent(entity), tick);
            }
            self.children.insert_tracked(entity, Children(kids), tick);
        } else {
            self.children.remove(entity);
        }

        // Reconcile `StableId` bidirectionally without leaving stale reverse-map entries.
        if let Some(old_stable) = self.entity_stable_ids.remove(entity) {
            if self.stable_ids.get(&old_stable) == Some(&entity) {
                self.stable_ids.remove(&old_stable);
            }
        }
        if let Some(stable) = src.entity_stable_ids.get(entity).copied() {
            if let Some(prev_owner) = self.stable_ids.insert(stable, entity) {
                if prev_owner != entity {
                    self.entity_stable_ids.remove(prev_owner);
                }
            }
            self.entity_stable_ids.insert_tracked(entity, stable, tick);
        }

        let src_types: Vec<TypeId> = src.custom_columns.keys().copied().collect();
        for tid in &src_types {
            let Some(src_col) = src.custom_columns.get(tid) else {
                continue;
            };
            let dst_col = self
                .custom_columns
                .entry(*tid)
                .or_insert_with(|| src_col.clone_empty());
            src_col.copy_entity_into(dst_col.as_mut(), entity, tick);
        }
        let extra: Vec<TypeId> = self
            .custom_columns
            .keys()
            .copied()
            .filter(|tid| !src_types.contains(tid))
            .collect();
        for tid in extra {
            if let Some(col) = self.custom_columns.get_mut(&tid) {
                col.remove_entity(entity);
            }
        }
    }

    /// Replaces this world's resources with a clone of `src`'s resources (score, ammo, cooldowns).
    pub fn copy_resources_from(&mut self, src: &World) {
        self.resources = src.resources.clone();
    }

    /// Materializes a fresh isolated [`World`] from a captured [`WorldSnapshot`] (`DET-005`).
    #[must_use]
    pub fn from_snapshot(snap: WorldSnapshot) -> Self {
        let mut world = Self::default();
        world.restore_snapshot(snap);
        world
    }
}

/// Zero-allocation 64-bit `presence_words` bitset iterator backing [`World::query_filtered`].
struct FilteredEntityIter<'a> {
    world: &'a World,
    filter: ArchetypeFilter,
    word_idx: usize,
    word_count: usize,
    current_bits: u64,
}

impl FilteredEntityIter<'_> {
    #[inline]
    fn compute_word(&self, w: usize) -> u64 {
        let base = w << 6;
        let rem = self.world.alive.len().saturating_sub(base);
        let mut bits = if rem >= 64 {
            u64::MAX
        } else if rem == 0 {
            return 0;
        } else {
            (1u64 << rem) - 1
        };

        let mut with = self.filter.with_mask;
        while with != 0 {
            let mask_bit = 1u16 << with.trailing_zeros();
            with &= with - 1;
            bits &= self.world.presence_word_for_mask_bit(mask_bit, w);
            if bits == 0 {
                return 0;
            }
        }

        let mut without = self.filter.without_mask;
        while without != 0 {
            let mask_bit = 1u16 << without.trailing_zeros();
            without &= without - 1;
            bits &= !self.world.presence_word_for_mask_bit(mask_bit, w);
            if bits == 0 {
                return 0;
            }
        }

        bits
    }
}

impl Iterator for FilteredEntityIter<'_> {
    type Item = Entity;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        loop {
            while self.current_bits == 0 {
                self.word_idx += 1;
                if self.word_idx >= self.word_count {
                    return None;
                }
                self.current_bits = self.compute_word(self.word_idx);
            }
            let bit = self.current_bits.trailing_zeros() as usize;
            self.current_bits &= self.current_bits - 1;
            let idx = (self.word_idx << 6) | bit;
            if idx < self.world.alive.len() && self.world.alive[idx] {
                let entity = Entity {
                    index: idx as u32,
                    generation: self.world.generations[idx],
                };
                if self.world.entity_matches_filter_exact(entity, self.filter) {
                    return Some(entity);
                }
            }
        }
    }
}

/// Serializable/in-memory ECS world state snapshot used by Play-in-Editor (`TOOL-004`).
#[derive(Clone, Debug)]
pub struct WorldSnapshot {
    pub tick: u64,
    generations: Vec<u32>,
    alive: Vec<bool>,
    free_indices: Vec<u32>,
    live_count: usize,
    pub(crate) stable_ids: BTreeMap<StableId, Entity>,
    pub(crate) entity_stable_ids: SparseSet<StableId>,
    pub transforms: SparseSet<Transform>,
    pub local_transforms: SparseSet<LocalTransform>,
    pub previous_transforms: SparseSet<PreviousTransform>,
    pub world_positions_64: SparseSet<monorok_core::WorldPos64>,
    pub velocities: SparseSet<Velocity>,
    pub physics_bodies: SparseSet<PhysicsBody>,
    pub renderables: SparseSet<Renderable>,
    pub audio_emitters: SparseSet<AudioEmitter>,
    pub point_lights: SparseSet<PointLight>,
    pub spot_lights: SparseSet<SpotLight>,
    pub parents: SparseSet<Parent>,
    pub children: SparseSet<Children>,
    custom_columns: BTreeMap<TypeId, Box<dyn ErasedColumn>>,
    pub reflection: ReflectionRegistry,
    resources: ResourceStore,
}

fn copy_column<T: Component>(
    dst: &mut SparseSet<T>,
    src: &SparseSet<T>,
    entity: Entity,
    tick: u64,
) {
    if let Some(v) = src.get(entity) {
        dst.insert_tracked(entity, v.clone(), tick);
    } else {
        dst.remove(entity);
    }
}
