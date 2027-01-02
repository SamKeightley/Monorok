//! Multi-threaded `TaskGraph` wave scheduler (`ParallelWaveSchedule`) and cache-line-packed
//! Structure-of-Arrays `ArchetypeStorage` (`JOB-002`, `DET-004`, `ENT-001`..`ENT-003`).

use std::collections::BTreeMap;

use monorok_core::{
    ComponentAccess, F32x4, F32x8, JobPool, Quat, TaskGraph, TaskGraphError, TaskId, Vec3, Vec3x4,
    Vec3x8,
};

use crate::{
    AcousticOcclusionSystem, ArchetypeMask, CapturePreviousTransformSystem, Entity,
    HierarchyPropagateSystem, LocalTransform, Parent, PhysicsBody, PhysicsIntegrationSystem,
    PreviousTransform, RenderCullAndSortSystem, Renderable, RigidBodyMode, Transform, Velocity,
    World,
};

/// Canonical component column IDs for automatic `TaskGraph` hazard analysis (`RAW`, `WAR`, `WAW`).
#[derive(Clone, Copy, Debug)]
pub struct EcsColumnId;

impl EcsColumnId {
    pub const TRANSFORM: u64 = 1;
    pub const PREV_TRANSFORM: u64 = 2;
    pub const WORLD_POS64: u64 = 3;
    pub const VELOCITY: u64 = 4;
    pub const PHYSICS: u64 = 5;
    pub const RENDERABLE: u64 = 6;
    pub const AUDIO: u64 = 7;
    pub const LIGHTS: u64 = 8;
    pub const HIERARCHY: u64 = 9;
    pub const CUSTOM: u64 = 10;
    pub const RESOURCES: u64 = 11;
    pub const EVENTS: u64 = 12;
    pub const LOCAL_TRANSFORM: u64 = 13;
}

/// Thread-local output delta produced by a [`ParallelWaveSystem`] executing concurrently on a
/// [`JobPool`] worker thread and committed deterministically in registration order (`DET-004`).
#[derive(Clone, Debug, Default)]
pub struct ParallelWaveDelta {
    pub transforms: Vec<(Entity, Transform)>,
    pub previous_transforms: Vec<(Entity, PreviousTransform)>,
    pub velocities: Vec<(Entity, Velocity)>,
    pub physics_bodies: Vec<(Entity, PhysicsBody)>,
    pub renderables: Vec<(Entity, Renderable)>,
    pub audio_attenuations: Vec<(Entity, f32, bool)>,
}

impl ParallelWaveDelta {
    pub fn apply(self, world: &mut World) {
        let tick = world.tick;
        for (e, prev) in self.previous_transforms {
            world.previous_transforms.insert_tracked(e, prev, tick);
        }
        for (e, tr) in self.transforms {
            if let Some(slot) = world.transforms.get_mut_tracked(e, tick) {
                *slot = tr;
            } else {
                world.transforms.insert_tracked(e, tr, tick);
            }
        }
        for (e, vel) in self.velocities {
            if let Some(slot) = world.velocities.get_mut_tracked(e, tick) {
                *slot = vel;
            }
        }
        for (e, body) in self.physics_bodies {
            if let Some(slot) = world.physics_bodies.get_mut_tracked(e, tick) {
                *slot = body;
            }
        }
        for (e, rend) in self.renderables {
            if let Some(slot) = world.renderables.get_mut_tracked(e, tick) {
                *slot = rend;
            }
        }
        for (e, atten, occ) in self.audio_attenuations {
            if let Some(slot) = world.audio_emitters.get_mut_tracked(e, tick) {
                slot.attenuation = atten;
                slot.occluded = occ;
            }
        }
    }
}

/// Concurrent ECS system declaring explicit column read/write [`ComponentAccess`] masks so
/// [`ParallelWaveSchedule`] dispatches disjoint systems across [`JobPool`] threads (`JOB-002`).
pub trait ParallelWaveSystem: Send + Sync {
    fn name(&self) -> &'static str;
    fn accesses(&self) -> &'static [ComponentAccess];
    fn evaluate_wave(&self, world: &World, dt: f32) -> ParallelWaveDelta;

    /// Optional zero-allocation in-place fast path invoked when a wave contains a single system.
    fn execute_in_place(&self, _world: &mut World, _dt: f32) -> bool {
        false
    }
}

impl ParallelWaveSystem for CapturePreviousTransformSystem {
    fn name(&self) -> &'static str {
        "CapturePreviousTransformSystem"
    }

    fn accesses(&self) -> &'static [ComponentAccess] {
        const ACCESS: [ComponentAccess; 2] = [
            ComponentAccess::read(EcsColumnId::TRANSFORM),
            ComponentAccess::write(EcsColumnId::PREV_TRANSFORM),
        ];
        &ACCESS
    }

    fn evaluate_wave(&self, world: &World, _dt: f32) -> ParallelWaveDelta {
        let mut delta = ParallelWaveDelta::default();
        delta.previous_transforms.reserve(world.transforms.len());
        for (entity, &tr) in world.transforms.iter() {
            delta
                .previous_transforms
                .push((entity, PreviousTransform(tr)));
        }
        delta
    }

    fn execute_in_place(&self, world: &mut World, _dt: f32) -> bool {
        let tick = world.tick;
        world.previous_transforms.copy_mapped_from(
            &world.transforms,
            |&tr| PreviousTransform(tr),
            tick,
        );
        true
    }
}

impl ParallelWaveSystem for HierarchyPropagateSystem {
    fn name(&self) -> &'static str {
        "HierarchyPropagateSystem"
    }

    fn accesses(&self) -> &'static [ComponentAccess] {
        const ACCESS: [ComponentAccess; 3] = [
            ComponentAccess::read(EcsColumnId::HIERARCHY),
            ComponentAccess::read(EcsColumnId::LOCAL_TRANSFORM),
            ComponentAccess::write(EcsColumnId::TRANSFORM),
        ];
        &ACCESS
    }

    fn evaluate_wave(&self, world: &World, _dt: f32) -> ParallelWaveDelta {
        let mut delta = ParallelWaveDelta::default();
        if world.local_transforms.is_empty() {
            return delta;
        }
        // Flat `O(1)` entity-slot lookup table reusing system scratch buffers across ticks!
        let max_idx = world
            .local_transforms
            .entities()
            .iter()
            .chain(world.transforms.entities().iter())
            .map(|e| e.index as usize)
            .max()
            .unwrap_or(0);
        let mut scratch = match self.scratch.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        scratch.resolved_transforms.clear();
        scratch.resolved_transforms.resize(max_idx + 1, None);
        let max_hops = world.entity_count().max(1);
        for (leaf, _) in world.local_transforms.iter() {
            if !world.is_alive(leaf)
                || scratch
                    .resolved_transforms
                    .get(leaf.index as usize)
                    .and_then(|&v| v)
                    .is_some()
            {
                continue;
            }
            scratch.stack.clear();
            let mut cur = leaf;
            let mut hops = 0usize;
            while world.is_alive(cur)
                && scratch
                    .resolved_transforms
                    .get(cur.index as usize)
                    .and_then(|&v| v)
                    .is_none()
                && hops <= max_hops
            {
                scratch.stack.push(cur);
                hops += 1;
                if let Some(Parent(p)) = world.parents.get(cur).copied() {
                    if p != cur && world.is_alive(p) {
                        cur = p;
                        continue;
                    }
                }
                break;
            }
            while let Some(node) = scratch.stack.pop() {
                let n_slot = node.index as usize;
                if let Some(Parent(p)) = world.parents.get(node).copied() {
                    if world.is_alive(p) {
                        if let Some(&LocalTransform(local)) = world.local_transforms.get(node) {
                            let parent_world = scratch
                                .resolved_transforms
                                .get(p.index as usize)
                                .and_then(|&v| v)
                                .or_else(|| world.transforms.get(p).copied())
                                .unwrap_or(Transform::IDENTITY);
                            let world_tr = parent_world.mul_transform(&local);
                            if n_slot < scratch.resolved_transforms.len() {
                                scratch.resolved_transforms[n_slot] = Some(world_tr);
                            }
                            delta.transforms.push((node, world_tr));
                        }
                        continue;
                    }
                }
                if let Some(&LocalTransform(local)) = world.local_transforms.get(node) {
                    if n_slot < scratch.resolved_transforms.len() {
                        scratch.resolved_transforms[n_slot] = Some(local);
                    }
                    delta.transforms.push((node, local));
                }
            }
        }
        delta
    }

    fn execute_in_place(&self, world: &mut World, _dt: f32) -> bool {
        let mut scratch = match self.scratch.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        let scratch = &mut *scratch;
        let _ = world.propagate_hierarchy_with_scratch(
            &mut scratch.stack,
            &mut scratch.resolved_words,
            &mut scratch.on_stack_words,
        );
        true
    }
}

impl ParallelWaveSystem for AcousticOcclusionSystem {
    fn name(&self) -> &'static str {
        "AcousticOcclusionSystem"
    }

    fn accesses(&self) -> &'static [ComponentAccess] {
        const ACCESS: [ComponentAccess; 2] = [
            ComponentAccess::read(EcsColumnId::TRANSFORM),
            ComponentAccess::write(EcsColumnId::AUDIO),
        ];
        &ACCESS
    }

    fn evaluate_wave(&self, world: &World, _dt: f32) -> ParallelWaveDelta {
        let mut delta = ParallelWaveDelta::default();
        delta.audio_attenuations.reserve(world.audio_emitters.len());
        for (entity, _) in world.audio_emitters.iter() {
            if let Some(tr) = world.transforms.get(entity) {
                let dist = tr.position.distance(self.listener_pos);
                let atten = (1.0 / (1.0 + dist * 0.05)).clamp(0.05, 1.0);
                delta
                    .audio_attenuations
                    .push((entity, atten, tr.position.z < -14.0));
            }
        }
        delta
    }

    fn execute_in_place(&self, world: &mut World, _dt: f32) -> bool {
        let transforms = &world.transforms;
        let emitters = &mut world.audio_emitters;
        for (entity, emitter) in emitters.iter_mut() {
            if let Some(tr) = transforms.get(entity) {
                let dist = tr.position.distance(self.listener_pos);
                emitter.attenuation = (1.0 / (1.0 + dist * 0.05)).clamp(0.05, 1.0);
                emitter.occluded = tr.position.z < -14.0;
            }
        }
        true
    }
}

impl ParallelWaveSystem for RenderCullAndSortSystem {
    fn name(&self) -> &'static str {
        "RenderCullAndSortSystem"
    }

    fn accesses(&self) -> &'static [ComponentAccess] {
        const ACCESS: [ComponentAccess; 2] = [
            ComponentAccess::read(EcsColumnId::TRANSFORM),
            ComponentAccess::write(EcsColumnId::RENDERABLE),
        ];
        &ACCESS
    }

    fn evaluate_wave(&self, world: &World, _dt: f32) -> ParallelWaveDelta {
        let max_sq = self.max_draw_distance * self.max_draw_distance;
        let mut delta = ParallelWaveDelta::default();
        delta.renderables.reserve(world.renderables.len());
        for (entity, rend) in world.renderables.iter() {
            if let Some(tr) = world.transforms.get(entity) {
                let mut updated = rend.clone();
                updated.culled = tr.position.length_sq() > max_sq;
                delta.renderables.push((entity, updated));
            }
        }
        delta
    }

    fn execute_in_place(&self, world: &mut World, _dt: f32) -> bool {
        let transforms = &world.transforms;
        let renderables = &mut world.renderables;
        let max_sq = self.max_draw_distance * self.max_draw_distance;
        for (entity, rend) in renderables.iter_mut() {
            if let Some(tr) = transforms.get(entity) {
                rend.culled = tr.position.length_sq() > max_sq;
            }
        }
        true
    }
}

impl ParallelWaveSystem for PhysicsIntegrationSystem {
    fn name(&self) -> &'static str {
        "PhysicsIntegrationSystem"
    }

    fn accesses(&self) -> &'static [ComponentAccess] {
        const ACCESS: [ComponentAccess; 3] = [
            ComponentAccess::write(EcsColumnId::PHYSICS),
            ComponentAccess::write(EcsColumnId::VELOCITY),
            ComponentAccess::write(EcsColumnId::TRANSFORM),
        ];
        &ACCESS
    }

    fn evaluate_wave(&self, world: &World, fixed_dt: f32) -> ParallelWaveDelta {
        let mut delta = ParallelWaveDelta::default();
        for (entity, &body_in) in world.physics_bodies.iter() {
            if body_in.mode != RigidBodyMode::Dynamic || body_in.sleeping {
                continue;
            }
            let (Some(&vel_in), Some(&tr_in)) =
                (world.velocities.get(entity), world.transforms.get(entity))
            else {
                continue;
            };
            let mut body = body_in;
            let mut vel = vel_in;
            let mut tr = tr_in;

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
            delta.physics_bodies.push((entity, body));
            delta.velocities.push((entity, vel));
            delta.transforms.push((entity, tr));
        }
        delta
    }

    fn execute_in_place(&self, world: &mut World, fixed_dt: f32) -> bool {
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
        true
    }
}

/// Multi-threaded wave schedule compiling [`ParallelWaveSystem`]s into hazard-free parallel waves
/// via [`TaskGraph`] and dispatching each wave across [`JobPool`] worker threads (`JOB-002`, `DET-004`).
#[derive(Default)]
pub struct ParallelWaveSchedule {
    systems: Vec<Box<dyn ParallelWaveSystem>>,
    compiled_waves: Vec<Vec<TaskId>>,
    waves_dirty: bool,
    last_compile_error: Option<TaskGraphError>,
}

impl std::fmt::Debug for ParallelWaveSchedule {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ParallelWaveSchedule")
            .field("system_count", &self.systems.len())
            .field("wave_count", &self.compiled_waves.len())
            .field("waves_dirty", &self.waves_dirty)
            .field("last_compile_error", &self.last_compile_error)
            .finish()
    }
}

impl ParallelWaveSchedule {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            systems: Vec::new(),
            compiled_waves: Vec::new(),
            waves_dirty: false,
            last_compile_error: None,
        }
    }

    pub fn add_system<S: ParallelWaveSystem + 'static>(&mut self, system: S) -> &mut Self {
        self.systems.push(Box::new(system));
        self.waves_dirty = true;
        self
    }

    /// Compiles registered systems into conflict-free parallel waves (`RAW`/`WAR`/`WAW` hazard-aware).
    ///
    /// # Errors
    /// Returns [`TaskGraphError`] if an explicit cycle exists.
    pub fn compile_waves(&mut self) -> Result<&[Vec<TaskId>], TaskGraphError> {
        if self.waves_dirty {
            let mut graph = TaskGraph::new();
            for sys in &self.systems {
                let _ = graph.add_task_with_access(sys.name(), sys.accesses());
            }
            match graph.compile_waves() {
                Ok(waves) => {
                    self.compiled_waves = waves;
                    self.waves_dirty = false;
                    self.last_compile_error = None;
                }
                Err(err) => {
                    self.last_compile_error = Some(err);
                    return Err(err);
                }
            }
        }
        Ok(&self.compiled_waves)
    }

    #[must_use]
    pub fn last_compile_error(&self) -> Option<&TaskGraphError> {
        self.last_compile_error.as_ref()
    }

    #[must_use]
    pub fn wave_count(&mut self) -> usize {
        self.compile_waves().map_or(0, <[Vec<TaskId>]>::len)
    }

    /// Fallible variant of [`Self::step_parallel`] propagating wave compilation errors (`TaskGraphError`).
    ///
    /// # Errors
    /// Returns [`TaskGraphError`] if compiling the system hazard DAG fails.
    pub fn try_step_parallel(
        &mut self,
        world: &mut World,
        pool: &JobPool,
        dt: f32,
    ) -> Result<(), TaskGraphError> {
        self.compile_waves()?;
        let sys_slice = &self.systems;
        for wave in &self.compiled_waves {
            if wave.len() == 1 {
                let sys = &sys_slice[wave[0].0];
                if !sys.execute_in_place(world, dt) {
                    let delta = sys.evaluate_wave(world, dt);
                    delta.apply(world);
                }
            } else {
                let world_ref: &World = world;
                let deltas = pool.parallel_map_deterministic(wave, 1, |_idx, &task_id| {
                    sys_slice[task_id.0].evaluate_wave(world_ref, dt)
                });
                for delta in deltas {
                    delta.apply(world);
                }
            }
        }
        world.tick += 1;
        Ok(())
    }

    /// Executes all waves across `pool`, running independent systems in each wave concurrently on
    /// worker threads (with zero-allocation `execute_in_place` fast-paths for single-system waves)
    /// and committing results in deterministic task order (`DET-004`).
    ///
    /// If wave compilation fails, records the error in [`Self::last_compile_error`] and falls back
    /// to deterministic sequential execution in registration order.
    pub fn step_parallel(&mut self, world: &mut World, pool: &JobPool, dt: f32) {
        if self.try_step_parallel(world, pool, dt).is_err() {
            for sys in &self.systems {
                if !sys.execute_in_place(world, dt) {
                    let delta = sys.evaluate_wave(world, dt);
                    delta.apply(world);
                }
            }
            world.tick += 1;
        }
    }
}

// ============================================================================
// Contiguous Structure-of-Arrays `ArchetypeStorage` (`ENT-001`, `ENT-003`)
// ============================================================================

/// Dense Structure-of-Arrays (`SoA`) archetype table storing entities sharing an identical
/// [`ArchetypeMask`] in lockstep contiguous arrays for zero-indirection SIMD iteration.
#[derive(Clone, Debug, Default)]
pub struct ArchetypeTable {
    pub mask: ArchetypeMask,
    entities: Vec<Entity>,
    transforms: Vec<Transform>,
    velocities: Vec<Velocity>,
    renderables: Vec<Renderable>,
}

impl ArchetypeTable {
    #[must_use]
    pub const fn new(mask: ArchetypeMask) -> Self {
        Self {
            mask,
            entities: Vec::new(),
            transforms: Vec::new(),
            velocities: Vec::new(),
            renderables: Vec::new(),
        }
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.entities.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entities.is_empty()
    }

    #[must_use]
    pub fn entities(&self) -> &[Entity] {
        &self.entities
    }

    #[must_use]
    pub fn transforms(&self) -> &[Transform] {
        &self.transforms
    }

    pub fn transforms_mut(&mut self) -> &mut [Transform] {
        &mut self.transforms
    }

    #[must_use]
    pub fn velocities(&self) -> &[Velocity] {
        &self.velocities
    }

    /// Vectorized 4-wide `Vec3x4` linear velocity integration across contiguous `SoA` rows (`ENT-003`).
    pub fn integrate_linear_simd4(&mut self, dt: f32) -> usize {
        self.integrate_linear_simd8(dt)
    }

    /// Vectorized 8-wide 256-bit `Vec3x8` (`AVX2+FMA`) linear velocity integration across contiguous `SoA` rows (`ENT-003`).
    pub fn integrate_linear_simd8(&mut self, dt: f32) -> usize {
        if self.transforms.len() != self.entities.len()
            || self.velocities.len() != self.entities.len()
        {
            return 0;
        }
        let n = self.entities.len();
        let dt8 = F32x8::splat(dt);
        let mut i = 0usize;
        while i + 8 <= n {
            let p = Vec3x8::from_aos(&[
                self.transforms[i].position,
                self.transforms[i + 1].position,
                self.transforms[i + 2].position,
                self.transforms[i + 3].position,
                self.transforms[i + 4].position,
                self.transforms[i + 5].position,
                self.transforms[i + 6].position,
                self.transforms[i + 7].position,
            ]);
            let v = Vec3x8::from_aos(&[
                self.velocities[i].linear,
                self.velocities[i + 1].linear,
                self.velocities[i + 2].linear,
                self.velocities[i + 3].linear,
                self.velocities[i + 4].linear,
                self.velocities[i + 5].linear,
                self.velocities[i + 6].linear,
                self.velocities[i + 7].linear,
            ]);
            let next_p = p.mul_add_scalar(v, dt8).to_aos();
            for (lane, &np) in next_p.iter().enumerate() {
                self.transforms[i + lane].position = np;
            }
            i += 8;
        }
        let dt4 = F32x4::splat(dt);
        while i + 4 <= n {
            let p = Vec3x4::from_aos([
                self.transforms[i].position,
                self.transforms[i + 1].position,
                self.transforms[i + 2].position,
                self.transforms[i + 3].position,
            ]);
            let v = Vec3x4::from_aos([
                self.velocities[i].linear,
                self.velocities[i + 1].linear,
                self.velocities[i + 2].linear,
                self.velocities[i + 3].linear,
            ]);
            let next_p = (p + v * dt4).to_aos();
            for (lane, &np) in next_p.iter().enumerate() {
                self.transforms[i + lane].position = np;
            }
            i += 4;
        }
        while i < n {
            self.transforms[i].position += self.velocities[i].linear * dt;
            i += 1;
        }
        n
    }
}

/// `O(1)` swap-remove archetype table registry keyed by [`ArchetypeMask`].
#[derive(Clone, Debug, Default)]
pub struct ArchetypeStorage {
    tables: BTreeMap<ArchetypeMask, ArchetypeTable>,
    entity_loc: Vec<Option<(ArchetypeMask, usize)>>,
}

impl ArchetypeStorage {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            tables: BTreeMap::new(),
            entity_loc: Vec::new(),
        }
    }

    /// Inserts or updates `(entity, transform, velocity, renderable)` in its matching `SoA` [`ArchetypeTable`] in `O(1)`.
    pub fn upsert_kinematic_renderable(
        &mut self,
        entity: Entity,
        transform: Transform,
        velocity: Option<Velocity>,
        renderable: Option<Renderable>,
    ) {
        let _ = self.remove(entity);
        let mut bits = ArchetypeMask::TRANSFORM;
        if velocity.is_some() {
            bits |= ArchetypeMask::VELOCITY;
        }
        if renderable.is_some() {
            bits |= ArchetypeMask::RENDERABLE;
        }
        let mask = ArchetypeMask(bits);
        let table = self
            .tables
            .entry(mask)
            .or_insert_with(|| ArchetypeTable::new(mask));
        let row = table.entities.len();
        table.entities.push(entity);
        table.transforms.push(transform);
        if let Some(v) = velocity {
            table.velocities.push(v);
        }
        if let Some(r) = renderable {
            table.renderables.push(r);
        }
        let slot = entity.index as usize;
        if slot >= self.entity_loc.len() {
            self.entity_loc.resize(slot + 1, None);
        }
        self.entity_loc[slot] = Some((mask, row));
    }

    /// Removes `entity` from its [`ArchetypeTable`] in `O(1)` via swap-remove.
    pub fn remove(&mut self, entity: Entity) -> bool {
        let slot = entity.index as usize;
        let Some((mask, row)) = self.entity_loc.get(slot).copied().flatten() else {
            return false;
        };
        let Some(table) = self.tables.get_mut(&mask) else {
            return false;
        };
        if row >= table.entities.len() || table.entities[row] != entity {
            return false;
        }
        self.entity_loc[slot] = None;
        table.entities.swap_remove(row);
        table.transforms.swap_remove(row);
        if !table.velocities.is_empty() {
            table.velocities.swap_remove(row);
        }
        if !table.renderables.is_empty() {
            table.renderables.swap_remove(row);
        }
        if let Some(&moved_ent) = table.entities.get(row) {
            self.entity_loc[moved_ent.index as usize] = Some((mask, row));
        }
        true
    }

    #[must_use]
    pub fn table(&self, mask: ArchetypeMask) -> Option<&ArchetypeTable> {
        self.tables.get(&mask)
    }

    pub fn table_mut(&mut self, mask: ArchetypeMask) -> Option<&mut ArchetypeTable> {
        self.tables.get_mut(&mask)
    }

    /// Integrates all archetype tables possessing both `TRANSFORM` and `VELOCITY` using 4-wide SIMD.
    pub fn step_all_kinematic_simd4(&mut self, dt: f32) -> usize {
        let mut total = 0usize;
        for (mask, table) in &mut self.tables {
            if (mask.0 & (ArchetypeMask::TRANSFORM | ArchetypeMask::VELOCITY))
                == (ArchetypeMask::TRANSFORM | ArchetypeMask::VELOCITY)
            {
                total += table.integrate_linear_simd4(dt);
            }
        }
        total
    }
}
