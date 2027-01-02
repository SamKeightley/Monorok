#![forbid(unsafe_code)]
//! `monorok-ecs`: Deterministic Entity Component System with object-like `EntityView` handles,
//! change-tracked contiguous component columns, extensible custom `Component` storage,
//! deferred `CommandBuffer` sync points (`ENT-004`), component reflection (`ENT-005`),
//! parent-child hierarchy components (`ENT-006`), and canonical frame schedules (`API-006`).

pub mod epistemic;
pub mod parallel_schedule;
pub mod perceptual_lod;
pub mod resources_events;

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

use std::any::{Any, TypeId};
use std::cmp::Reverse;
use std::collections::{BTreeMap, BinaryHeap};
use std::fmt;

use monorok_core::{Fnv64Hasher, GenerationId, JobPool, Mat4, Quat, StableId, Vec3};

/// Generational entity handle (`HND-001`, `ENT-002`).
pub type Entity = GenerationId;

/// Blanket trait implemented automatically for all thread-safe cloneable debuggable component types.
pub trait Component: Any + Send + Sync + fmt::Debug + Clone {}
impl<T: Any + Send + Sync + fmt::Debug + Clone> Component for T {}

// ============================================================================
// O(1) Swap-Remove + 64-Bit Presence-Bitset SparseSet (`ENT-001`, `ENT-003`, `ENT-007`)
// ============================================================================

/// Contiguous dense component column with `O(1)` swap-remove insertion/deletion, `64`-entity
/// hierarchical presence bitmasks (`presence_words`), canonical ascending `Entity` bitset iteration,
/// and per-slot change-detection tick stamps (`ENT-007`).
#[derive(Clone, Debug)]
pub struct SparseSet<T> {
    sparse: Vec<Option<usize>>,
    presence_words: Vec<u64>,
    dense_entities: Vec<Entity>,
    dense_values: Vec<T>,
    changed_ticks: Vec<u64>,
}

impl<T> Default for SparseSet<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> SparseSet<T> {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            sparse: Vec::new(),
            presence_words: Vec::new(),
            dense_entities: Vec::new(),
            dense_values: Vec::new(),
            changed_ticks: Vec::new(),
        }
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.dense_values.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.dense_values.is_empty()
    }

    /// 64-entity presence bitset words (`bit (idx & 63)` of word `idx >> 6` is `1` iff slot `idx` is occupied).
    #[must_use]
    pub fn presence_words(&self) -> &[u64] {
        &self.presence_words
    }

    #[must_use]
    pub fn entities(&self) -> &[Entity] {
        &self.dense_entities
    }

    #[must_use]
    pub fn values(&self) -> &[T] {
        &self.dense_values
    }

    pub fn values_mut(&mut self) -> &mut [T] {
        &mut self.dense_values
    }

    pub fn insert(&mut self, entity: Entity, value: T) {
        self.insert_tracked(entity, value, 0);
    }

    /// Inserts or overwrites `entity`'s component in `O(1)` amortized time and records `tick` (`ENT-007`).
    pub fn insert_tracked(&mut self, entity: Entity, value: T, tick: u64) {
        if entity.generation == 0 {
            return;
        }
        let idx = entity.index as usize;
        if idx >= self.sparse.len() {
            self.sparse.resize(idx + 1, None);
        }
        let word_idx = idx >> 6;
        if word_idx >= self.presence_words.len() {
            self.presence_words.resize(word_idx + 1, 0);
        }

        if let Some(dense_idx) = self.sparse[idx] {
            let existing = self.dense_entities[dense_idx];
            if existing.generation != entity.generation {
                // Reject strictly older (stale) generations so a despawned handle never clobbers a
                // live occupant, while allowing a newer generation to evict any stale ghost left in
                // the slot so future inserts are never permanently wedged.
                let is_older = existing.generation.wrapping_sub(entity.generation) < (u32::MAX / 2);
                if is_older {
                    return;
                }
                self.dense_entities[dense_idx] = entity;
            }
            self.presence_words[word_idx] |= 1u64 << (idx & 63);
            self.dense_values[dense_idx] = value;
            self.changed_ticks[dense_idx] = tick;
            return;
        }

        self.presence_words[word_idx] |= 1u64 << (idx & 63);
        let dense_idx = self.dense_values.len();
        self.sparse[idx] = Some(dense_idx);
        self.dense_entities.push(entity);
        self.dense_values.push(value);
        self.changed_ticks.push(tick);
    }

    /// Removes `entity`'s component in `O(1)` time via dense `swap_remove` without shifting trailing elements.
    pub fn remove(&mut self, entity: Entity) -> Option<T> {
        let idx = entity.index as usize;
        let dense_idx = (*self.sparse.get(idx)?)?;
        if self.dense_entities[dense_idx] != entity {
            return None;
        }
        self.sparse[idx] = None;
        if let Some(word) = self.presence_words.get_mut(idx >> 6) {
            *word &= !(1u64 << (idx & 63));
        }
        self.dense_entities.swap_remove(dense_idx);
        self.changed_ticks.swap_remove(dense_idx);
        let removed = self.dense_values.swap_remove(dense_idx);
        if let Some(&moved_ent) = self.dense_entities.get(dense_idx) {
            self.sparse[moved_ent.index as usize] = Some(dense_idx);
        }
        Some(removed)
    }

    #[inline]
    #[must_use]
    pub fn contains(&self, entity: Entity) -> bool {
        let idx = entity.index as usize;
        let has_bit = self
            .presence_words
            .get(idx >> 6)
            .is_some_and(|&w| (w & (1u64 << (idx & 63))) != 0);
        has_bit
            && self
                .sparse
                .get(idx)
                .and_then(|&d| d)
                .is_some_and(|d| self.dense_entities[d] == entity)
    }

    #[inline]
    #[must_use]
    pub fn get(&self, entity: Entity) -> Option<&T> {
        let idx = entity.index as usize;
        let word = *self.presence_words.get(idx >> 6)?;
        if (word & (1u64 << (idx & 63))) == 0 {
            return None;
        }
        let dense_idx = (*self.sparse.get(idx)?)?;
        if self.dense_entities[dense_idx] == entity {
            Some(&self.dense_values[dense_idx])
        } else {
            None
        }
    }

    #[inline]
    #[must_use]
    pub fn get_mut(&mut self, entity: Entity) -> Option<&mut T> {
        let dense_idx = (*self.sparse.get(entity.index as usize)?)?;
        if self.dense_entities[dense_idx] == entity {
            Some(&mut self.dense_values[dense_idx])
        } else {
            None
        }
    }

    /// Mutably borrows `entity`'s component while stamping `current_tick` for change detection (`ENT-007`).
    #[inline]
    #[must_use]
    pub fn get_mut_tracked(&mut self, entity: Entity, current_tick: u64) -> Option<&mut T> {
        let dense_idx = (*self.sparse.get(entity.index as usize)?)?;
        if self.dense_entities[dense_idx] == entity {
            self.changed_ticks[dense_idx] = current_tick;
            Some(&mut self.dense_values[dense_idx])
        } else {
            None
        }
    }

    #[must_use]
    pub fn changed_tick(&self, entity: Entity) -> Option<u64> {
        let dense_idx = (*self.sparse.get(entity.index as usize)?)?;
        if self.dense_entities[dense_idx] == entity {
            Some(self.changed_ticks[dense_idx])
        } else {
            None
        }
    }

    /// Bulk-clones structure and mapped values from `src` in `O(N)` contiguous slice sweeps
    /// (`0` per-entity sparse hash probes and `0` steady-state heap allocations once warmed).
    pub fn copy_mapped_from<S, F>(&mut self, src: &SparseSet<S>, mut map_fn: F, tick: u64)
    where
        F: FnMut(&S) -> T,
    {
        self.sparse.clear();
        self.sparse.extend_from_slice(&src.sparse);
        self.presence_words.clear();
        self.presence_words.extend_from_slice(&src.presence_words);
        self.dense_entities.clear();
        self.dense_entities.extend_from_slice(&src.dense_entities);
        self.dense_values.clear();
        self.dense_values.reserve(src.dense_values.len());
        for val in &src.dense_values {
            self.dense_values.push(map_fn(val));
        }
        self.changed_ticks.clear();
        self.changed_ticks.resize(src.dense_values.len(), tick);
    }

    /// Iterates `(Entity, &T)` in canonical ascending `Entity.index` order via `64`-bit presence words (`ENT-003`).
    #[must_use]
    #[allow(clippy::iter_without_into_iter)]
    pub fn iter(&self) -> SparseSetOrderedIter<'_, T> {
        let first_bits = self.presence_words.first().copied().unwrap_or(0);
        SparseSetOrderedIter {
            set: self,
            word_idx: 0,
            current_bits: first_bits,
        }
    }

    pub fn iter_mut(&mut self) -> impl Iterator<Item = (Entity, &mut T)> {
        self.dense_entities
            .iter()
            .copied()
            .zip(self.dense_values.iter_mut())
    }

    /// Iterates only components inserted or mutably tracked strictly after `since_tick` in canonical order (`ENT-007`).
    pub fn iter_changed_since(&self, since_tick: u64) -> impl Iterator<Item = (Entity, &T)> {
        self.iter().filter(move |&(entity, _)| {
            self.changed_tick(entity)
                .is_some_and(|tick| tick > since_tick)
        })
    }
}

/// Zero-allocation bitset-driven iterator yielding `(Entity, &T)` in ascending `Entity.index` order.
#[derive(Debug)]
pub struct SparseSetOrderedIter<'a, T> {
    set: &'a SparseSet<T>,
    word_idx: usize,
    current_bits: u64,
}

impl<'a, T> Iterator for SparseSetOrderedIter<'a, T> {
    type Item = (Entity, &'a T);

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        loop {
            while self.current_bits == 0 {
                self.word_idx += 1;
                if self.word_idx >= self.set.presence_words.len() {
                    return None;
                }
                self.current_bits = self.set.presence_words[self.word_idx];
            }
            let bit = self.current_bits.trailing_zeros() as usize;
            self.current_bits &= self.current_bits - 1;
            let ent_idx = (self.word_idx << 6) | bit;
            if let Some(Some(dense_idx)) = self.set.sparse.get(ent_idx) {
                return Some((
                    self.set.dense_entities[*dense_idx],
                    &self.set.dense_values[*dense_idx],
                ));
            }
        }
    }
}

/// Zero-allocation 64-way bitset-accelerated 2-column join yielding `(Entity, &A, &B)` in canonical ascending `Entity` order (`ENT-003`).
pub fn query_join_2<'a, A, B>(
    col_a: &'a SparseSet<A>,
    col_b: &'a SparseSet<B>,
) -> impl Iterator<Item = (Entity, &'a A, &'a B)> + 'a {
    let word_count = col_a.presence_words.len().min(col_b.presence_words.len());
    (0..word_count).flat_map(move |w| {
        let mut bits = col_a.presence_words[w] & col_b.presence_words[w];
        std::iter::from_fn(move || {
            while bits != 0 {
                let bit = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let idx = (w << 6) | bit;
                let (Some(Some(da)), Some(Some(db))) =
                    (col_a.sparse.get(idx), col_b.sparse.get(idx))
                else {
                    continue;
                };
                let ea = col_a.dense_entities[*da];
                if ea == col_b.dense_entities[*db] {
                    return Some((ea, &col_a.dense_values[*da], &col_b.dense_values[*db]));
                }
            }
            None
        })
    })
}

/// Zero-allocation mutable 2-column join yielding `(Entity, &mut A, &B)` (`ENT-003`).
pub fn query_join_2_mut<'a, A, B>(
    col_a: &'a mut SparseSet<A>,
    col_b: &'a SparseSet<B>,
) -> impl Iterator<Item = (Entity, &'a mut A, &'a B)> + 'a {
    col_a
        .iter_mut()
        .filter_map(move |(e, a)| col_b.get(e).map(|b| (e, a, b)))
}

/// Zero-allocation 64-way bitset-accelerated 3-column join yielding `(Entity, &A, &B, &C)` in canonical ascending `Entity` order (`ENT-003`).
pub fn query_join_3<'a, A, B, C>(
    col_a: &'a SparseSet<A>,
    col_b: &'a SparseSet<B>,
    col_c: &'a SparseSet<C>,
) -> impl Iterator<Item = (Entity, &'a A, &'a B, &'a C)> + 'a {
    let word_count = col_a
        .presence_words
        .len()
        .min(col_b.presence_words.len())
        .min(col_c.presence_words.len());
    (0..word_count).flat_map(move |w| {
        let mut bits = col_a.presence_words[w] & col_b.presence_words[w] & col_c.presence_words[w];
        std::iter::from_fn(move || {
            while bits != 0 {
                let bit = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let idx = (w << 6) | bit;
                let (Some(Some(da)), Some(Some(db)), Some(Some(dc))) = (
                    col_a.sparse.get(idx),
                    col_b.sparse.get(idx),
                    col_c.sparse.get(idx),
                ) else {
                    continue;
                };
                let ea = col_a.dense_entities[*da];
                if ea == col_b.dense_entities[*db] && ea == col_c.dense_entities[*dc] {
                    return Some((
                        ea,
                        &col_a.dense_values[*da],
                        &col_b.dense_values[*db],
                        &col_c.dense_values[*dc],
                    ));
                }
            }
            None
        })
    })
}

trait ErasedColumn: fmt::Debug + Send + Sync {
    fn as_any(&self) -> &dyn Any;
    fn as_any_mut(&mut self) -> &mut dyn Any;
    fn type_name(&self) -> &'static str;
    fn remove_entity(&mut self, entity: Entity);
    fn contains_entity(&self, entity: Entity) -> bool;
    fn presence_word(&self, word_idx: usize) -> u64;
    fn clone_box(&self) -> Box<dyn ErasedColumn>;
    fn clone_empty(&self) -> Box<dyn ErasedColumn>;
    fn copy_entity_into(&self, dst: &mut dyn ErasedColumn, entity: Entity, tick: u64);
    fn contribute_state_hash(&self, hasher: &mut Fnv64Hasher);
}

impl Clone for Box<dyn ErasedColumn> {
    fn clone(&self) -> Self {
        self.clone_box()
    }
}

impl<T: Component> ErasedColumn for SparseSet<T> {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }

    fn type_name(&self) -> &'static str {
        std::any::type_name::<T>()
    }

    fn remove_entity(&mut self, entity: Entity) {
        self.remove(entity);
    }

    fn contains_entity(&self, entity: Entity) -> bool {
        self.contains(entity)
    }

    fn presence_word(&self, word_idx: usize) -> u64 {
        self.presence_words.get(word_idx).copied().unwrap_or(0)
    }

    fn clone_box(&self) -> Box<dyn ErasedColumn> {
        Box::new(self.clone())
    }

    fn clone_empty(&self) -> Box<dyn ErasedColumn> {
        Box::new(SparseSet::<T>::new())
    }

    fn copy_entity_into(&self, dst: &mut dyn ErasedColumn, entity: Entity, tick: u64) {
        let Some(dst_set) = dst.as_any_mut().downcast_mut::<SparseSet<T>>() else {
            return;
        };
        if let Some(v) = self.get(entity) {
            dst_set.insert_tracked(entity, v.clone(), tick);
        } else {
            dst_set.remove(entity);
        }
    }

    fn contribute_state_hash(&self, hasher: &mut Fnv64Hasher) {
        hasher.write_u64(self.len() as u64);
        for (entity, value) in self.iter() {
            hasher.write_u32(entity.index);
            hasher.write_u32(entity.generation);
            hasher.write_str(&format!("{value:?}"));
        }
    }
}

// ============================================================================
// Built-In Core Components (`MATH-002`, `ENT-006`, `PHY-003`)
// ============================================================================

/// Full 3D spatial translation, unit-quaternion orientation, and non-uniform scale.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Transform {
    pub position: Vec3,
    pub rotation: Quat,
    pub scale: Vec3,
}

impl Default for Transform {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl Transform {
    pub const IDENTITY: Self = Self {
        position: Vec3::ZERO,
        rotation: Quat::IDENTITY,
        scale: Vec3::ONE,
    };

    #[must_use]
    pub const fn from_xyz(x: f32, y: f32, z: f32) -> Self {
        Self::from_position(Vec3::new(x, y, z))
    }

    #[must_use]
    pub const fn from_position(position: Vec3) -> Self {
        Self {
            position,
            rotation: Quat::IDENTITY,
            scale: Vec3::ONE,
        }
    }

    #[must_use]
    pub fn with_rotation_y(mut self, yaw_radians: f32) -> Self {
        self.rotation = Quat::from_rotation_y(yaw_radians);
        self
    }

    #[must_use]
    pub const fn with_uniform_scale(mut self, uniform: f32) -> Self {
        self.scale = Vec3::splat(uniform);
        self
    }

    #[must_use]
    pub fn forward(&self) -> Vec3 {
        self.rotation * Vec3::NEG_Z
    }

    #[must_use]
    pub fn right(&self) -> Vec3 {
        self.rotation * Vec3::X
    }

    #[must_use]
    pub fn up(&self) -> Vec3 {
        self.rotation * Vec3::Y
    }

    #[must_use]
    pub fn to_matrix(&self) -> Mat4 {
        Mat4::from_scale_rotation_translation(self.scale, self.rotation, self.position)
    }

    /// Composes `self` (parent world transform) with `child` (local transform).
    #[must_use]
    pub fn mul_transform(&self, child: &Self) -> Self {
        let scaled_offset = self.scale.component_mul(child.position);
        Self {
            position: self.position + (self.rotation * scaled_offset),
            rotation: (self.rotation * child.rotation).normalize(),
            scale: self.scale.component_mul(child.scale),
        }
    }

    /// Smoothly blends between `self` (previous tick) and `next` (current tick) by `alpha` (`PHY-003`).
    #[must_use]
    pub fn interpolate(&self, next: &Self, alpha: f32) -> Self {
        let t = alpha.clamp(0.0, 1.0);
        Self {
            position: self.position.lerp(next.position, t),
            rotation: self.rotation.slerp(next.rotation, t),
            scale: self.scale.lerp(next.scale, t),
        }
    }
}

/// Previous fixed-tick transform snapshot used for jitter-free render extraction (`PHY-003`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PreviousTransform(pub Transform);

/// Linear and angular velocity integrated each fixed simulation tick.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Velocity {
    pub linear: Vec3,
    pub angular_y: f32,
}

impl Velocity {
    #[must_use]
    pub const fn from_linear(linear: Vec3) -> Self {
        Self {
            linear,
            angular_y: 0.0,
        }
    }
}

/// Parent relationship component for ECS-native hierarchies (`ENT-006`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Parent(pub Entity);

/// Ordered child list component for ECS-native hierarchies (`ENT-006`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Children(pub Vec<Entity>);

/// Parent-relative 3D transform (`position + rotation + scale`) cascaded into world [`Transform`]
/// by [`World::propagate_hierarchy`] and [`HierarchyPropagateSystem`] (`ENT-006`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct LocalTransform(pub Transform);

impl LocalTransform {
    #[must_use]
    pub const fn from_xyz(x: f32, y: f32, z: f32) -> Self {
        Self(Transform::from_xyz(x, y, z))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RigidBodyMode {
    Static,
    Dynamic,
    Kinematic,
}

/// Physics body state synchronized with `monorok-physics`.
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

/// Ground-anchored horizontal wind shear applied to a rendered instance's world `3×4` affine
/// matrix (`x' = x + shear_x * (y - base_y)`, `z' = z + shear_z * (y - base_y)`, `y' = y`).
///
/// Keeps roots and ground-touching foliage strictly planted at `y = base_y` with zero vertical
/// lift or sinking while swaying freely in 360° with live wind gusts and direction, at zero
/// `BLAS` refit cost and with exact motion vectors via `prev_shear_xz`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct WindShear {
    pub shear_xz: [f32; 2],
    pub prev_shear_xz: [f32; 2],
    pub base_y: f32,
}

impl WindShear {
    /// Applies horizontal wind shear `(sx, sz)` anchored at world height `self.base_y` on the
    /// left of row-major `3×4` affine world matrix `mat`.
    ///
    /// For any world point `(x, y, z) = mat * v`:
    /// - `x' = x + sx * (y - base_y)`
    /// - `y' = y` (strictly zero vertical displacement)
    /// - `z' = z + sz * (y - base_y)`
    #[inline]
    #[must_use]
    pub fn apply_to_3x4(&self, mut mat: [[f32; 4]; 3], shear_xz: [f32; 2]) -> [[f32; 4]; 3] {
        let sx = shear_xz[0];
        let sz = shear_xz[1];
        if sx == 0.0 && sz == 0.0 {
            return mat;
        }
        let r1 = mat[1];
        mat[0][0] += sx * r1[0];
        mat[0][1] += sx * r1[1];
        mat[0][2] += sx * r1[2];
        mat[0][3] += sx * (r1[3] - self.base_y);
        mat[2][0] += sz * r1[0];
        mat[2][1] += sz * r1[1];
        mat[2][2] += sz * r1[2];
        mat[2][3] += sz * (r1[3] - self.base_y);
        mat
    }
}

/// Spatial audio emitter synchronized with `monorok-audio`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AudioEmitter {
    pub bus_id: u16,
    pub gain_db: f32,
    pub occluded: bool,
    pub attenuation: f32,
}

/// Dynamic omnidirectional punctual light consumed by `monorok-render` and hardware RT `ReSTIR DI` (`REN-003`, `REN-M04`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PointLight {
    pub color: Vec3,
    pub intensity_lumens: f32,
    pub range_m: f32,
    pub source_radius_m: f32,
    pub cast_shadows: bool,
}

impl Default for PointLight {
    fn default() -> Self {
        Self {
            color: Vec3::new(1.0, 0.94, 0.84),
            intensity_lumens: 12.0,
            range_m: 16.0,
            source_radius_m: 0.06,
            cast_shadows: true,
        }
    }
}

/// Dynamic cone spotlight (`Transform::forward()` = `-Z` axis) consumed by hardware RT `ReSTIR DI` & volumetrics (`REN-003`, `REN-M04`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpotLight {
    pub color: Vec3,
    pub intensity_lumens: f32,
    pub range_m: f32,
    pub inner_cone_rad: f32,
    pub outer_cone_rad: f32,
    pub source_radius_m: f32,
    pub cast_shadows: bool,
}

impl Default for SpotLight {
    fn default() -> Self {
        Self {
            color: Vec3::new(1.0, 0.96, 0.90),
            intensity_lumens: 24.0,
            range_m: 25.0,
            inner_cone_rad: 0.30,
            outer_cone_rad: 0.55,
            source_radius_m: 0.08,
            cast_shadows: true,
        }
    }
}

// ============================================================================
// Component Reflection Metadata (`ENT-005`)
// ============================================================================

/// Scalar/composite field type reflected for editor inspectors and serialization (`ENT-005`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReflectedFieldKind {
    Bool,
    U16,
    U32,
    F32,
    Vec3,
    Quat,
    EntityHandle,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FieldMeta {
    pub name: &'static str,
    pub kind: ReflectedFieldKind,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ComponentMeta {
    pub type_name: &'static str,
    pub stable_id: StableId,
    pub fields: Vec<FieldMeta>,
}

/// Runtime component reflection registry driving editor inspectors, schemas, and scene serialization (`ENT-005`).
#[derive(Clone, Debug)]
pub struct ReflectionRegistry {
    components: BTreeMap<StableId, ComponentMeta>,
}

impl Default for ReflectionRegistry {
    fn default() -> Self {
        Self::with_builtins()
    }
}

impl ReflectionRegistry {
    #[must_use]
    #[allow(clippy::too_many_lines)]
    pub fn with_builtins() -> Self {
        let mut reg = Self {
            components: BTreeMap::new(),
        };
        reg.register(
            "Transform",
            vec![
                FieldMeta {
                    name: "position",
                    kind: ReflectedFieldKind::Vec3,
                },
                FieldMeta {
                    name: "rotation",
                    kind: ReflectedFieldKind::Quat,
                },
                FieldMeta {
                    name: "scale",
                    kind: ReflectedFieldKind::Vec3,
                },
            ],
        );
        reg.register(
            "Velocity",
            vec![
                FieldMeta {
                    name: "linear",
                    kind: ReflectedFieldKind::Vec3,
                },
                FieldMeta {
                    name: "angular_y",
                    kind: ReflectedFieldKind::F32,
                },
            ],
        );
        reg.register(
            "Renderable",
            vec![
                FieldMeta {
                    name: "meshlet_asset_id",
                    kind: ReflectedFieldKind::U32,
                },
                FieldMeta {
                    name: "material_slot",
                    kind: ReflectedFieldKind::U32,
                },
                FieldMeta {
                    name: "cast_shadows",
                    kind: ReflectedFieldKind::Bool,
                },
                FieldMeta {
                    name: "visible",
                    kind: ReflectedFieldKind::Bool,
                },
            ],
        );
        reg.register(
            "PointLight",
            vec![
                FieldMeta {
                    name: "color",
                    kind: ReflectedFieldKind::Vec3,
                },
                FieldMeta {
                    name: "intensity_lumens",
                    kind: ReflectedFieldKind::F32,
                },
                FieldMeta {
                    name: "range_m",
                    kind: ReflectedFieldKind::F32,
                },
            ],
        );
        reg.register(
            "SpotLight",
            vec![
                FieldMeta {
                    name: "color",
                    kind: ReflectedFieldKind::Vec3,
                },
                FieldMeta {
                    name: "intensity_lumens",
                    kind: ReflectedFieldKind::F32,
                },
                FieldMeta {
                    name: "range_m",
                    kind: ReflectedFieldKind::F32,
                },
                FieldMeta {
                    name: "outer_cone_rad",
                    kind: ReflectedFieldKind::F32,
                },
            ],
        );
        reg.register(
            "LocalTransform",
            vec![
                FieldMeta {
                    name: "position",
                    kind: ReflectedFieldKind::Vec3,
                },
                FieldMeta {
                    name: "rotation",
                    kind: ReflectedFieldKind::Quat,
                },
                FieldMeta {
                    name: "scale",
                    kind: ReflectedFieldKind::Vec3,
                },
            ],
        );
        reg
    }

    pub fn register(&mut self, type_name: &'static str, fields: Vec<FieldMeta>) -> StableId {
        let stable_id = StableId::from_path(type_name);
        self.components.insert(
            stable_id,
            ComponentMeta {
                type_name,
                stable_id,
                fields,
            },
        );
        stable_id
    }

    #[must_use]
    pub fn get_by_name(&self, type_name: &str) -> Option<&ComponentMeta> {
        self.components.get(&StableId::from_path(type_name))
    }

    pub fn iter(&self) -> impl Iterator<Item = (&StableId, &ComponentMeta)> {
        self.components.iter()
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.components.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.components.is_empty()
    }
}

// ============================================================================
// Archetype Summary & Friendly Object-Like `EntityView` (`ENT-001`, `ENT-002`)
// ============================================================================

/// Bitmask summary of built-in component membership grouping entities by shape (`ENT-001`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ArchetypeMask(pub u16);

impl ArchetypeMask {
    pub const TRANSFORM: u16 = 1 << 0;
    pub const VELOCITY: u16 = 1 << 1;
    pub const PHYSICS: u16 = 1 << 2;
    pub const RENDERABLE: u16 = 1 << 3;
    pub const AUDIO: u16 = 1 << 4;
    pub const HIERARCHY: u16 = 1 << 5;
    pub const CUSTOM: u16 = 1 << 6;
    pub const LIGHT: u16 = 1 << 7;
}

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
    stable_ids: BTreeMap<StableId, Entity>,
    entity_stable_ids: SparseSet<StableId>,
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
    stable_ids: BTreeMap<StableId, Entity>,
    entity_stable_ids: SparseSet<StableId>,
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

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Clone, Copy, Debug, PartialEq)]
    struct Health {
        hp: i32,
    }

    fn build_seeded_world() -> (World, DeterministicSchedule) {
        let mut world = World::new();
        let e = world.spawn();
        world
            .transforms
            .insert(e, Transform::from_xyz(2.0, 10.0, -8.0));
        world
            .velocities
            .insert(e, Velocity::from_linear(Vec3::new(0.5, 0.0, 0.0)));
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
            .add_system(CapturePreviousTransformSystem)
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

    #[test]
    fn command_buffer_custom_components_and_change_detection_work_together() {
        let mut world = World::new();
        let mut cmd = CommandBuffer::new();
        cmd.spawn_with(|w, e| {
            w.transforms
                .insert_tracked(e, Transform::from_xyz(1.0, 2.0, 3.0), 1);
            w.insert_custom(e, Health { hp: 100 });
        });
        cmd.apply(&mut world);
        assert_eq!(world.entity_count(), 1);

        let e = world.entities().next().unwrap();
        assert_eq!(
            world.entity(e).unwrap().custom::<Health>(),
            Some(&Health { hp: 100 })
        );
        assert_eq!(world.transforms.iter_changed_since(0).count(), 1);
        assert_eq!(world.transforms.iter_changed_since(1).count(), 0);

        world.tick = 5;
        world.transforms.get_mut_tracked(e, 5).unwrap().position.x = 9.0;
        assert_eq!(world.transforms.iter_changed_since(2).count(), 1);
    }

    #[test]
    fn transform_interpolation_blends_between_fixed_ticks() {
        #[derive(Clone, Debug, PartialEq)]
        struct MatchClock(u32);
        #[derive(Debug, PartialEq)]
        struct DamageDealt {
            amount: i32,
        }

        let (mut world, mut sched) = build_seeded_world();
        let e = world.entities().next().unwrap();
        sched.step(&mut world, 1.0 / 60.0);

        let prev = world.previous_transforms.get(e).unwrap().0.position;
        let curr = world.transforms.get(e).unwrap().position;
        let mid = world.interpolated_transform(e, 0.5).unwrap().position;
        assert!((mid.x - f32::midpoint(prev.x, curr.x)).abs() < 1e-5);

        // Verify typed Resources, double-buffered Events<E>, and ArchetypeFilter (`ENT-008`, `ENT-010`).
        world.insert_resource(MatchClock(90));
        world.resource_mut::<MatchClock>().unwrap().0 -= 1;
        assert_eq!(world.resource::<MatchClock>(), Some(&MatchClock(89)));

        world.send_event(DamageDealt { amount: 25 });
        assert_eq!(world.read_events::<DamageDealt>().len(), 1);
        world.swap_event_buffers();
        assert_eq!(world.read_events::<DamageDealt>().len(), 1);
        world.swap_event_buffers();
        assert_eq!(world.read_events::<DamageDealt>().len(), 0);

        let filter = ArchetypeFilter::new()
            .with(ArchetypeMask::TRANSFORM | ArchetypeMask::RENDERABLE)
            .without(ArchetypeMask::AUDIO);
        assert_eq!(world.query_filtered(filter).count(), 1);

        // Verify zero-alloc `query_join_2` / `query_join_3` & deterministic `JobPool` parallel ECS integration (`ENT-003`, `DET-004`).
        assert_eq!(
            query_join_3(&world.transforms, &world.velocities, &world.renderables).count(),
            1
        );
        let (mut w_single, _) = build_seeded_world();
        let (mut w_multi, _) = build_seeded_world();
        for i in 0..40 {
            let ea = w_single.spawn();
            let eb = w_multi.spawn();
            w_single
                .transforms
                .insert(ea, Transform::from_xyz(i as f32, 1.0, 0.0));
            w_multi
                .transforms
                .insert(eb, Transform::from_xyz(i as f32, 1.0, 0.0));
            w_single
                .velocities
                .insert(ea, Velocity::from_linear(Vec3::new(1.5, 0.25, -0.5)));
            w_multi
                .velocities
                .insert(eb, Velocity::from_linear(Vec3::new(1.5, 0.25, -0.5)));
        }
        assert_eq!(
            w_single.par_integrate_velocities(&JobPool::new(1), 1.0 / 60.0, 8),
            41
        );
        assert_eq!(
            w_multi.par_integrate_velocities(&JobPool::new(4), 1.0 / 60.0, 8),
            41
        );
        assert_eq!(w_single.state_hash(), w_multi.state_hash());
    }

    #[test]
    fn o1_bitset_sparse_set_pie_custom_snapshot_archetypes_and_parallel_waves_work() {
        // 1. Out-of-order O(1) insert + O(1) swap-remove still yields canonical ascending order via 64-bit presence words!
        let mut set = SparseSet::<i32>::new();
        for idx in [130u32, 5, 64, 0, 63, 199, 12] {
            set.insert(
                Entity {
                    index: idx,
                    generation: 1,
                },
                idx as i32 * 10,
            );
        }
        assert_eq!(
            set.remove(Entity {
                index: 64,
                generation: 1
            }),
            Some(640)
        );
        assert_eq!(
            set.remove(Entity {
                index: 0,
                generation: 1
            }),
            Some(0)
        );
        let ordered_indices: Vec<u32> = set.iter().map(|(e, _)| e.index).collect();
        assert_eq!(ordered_indices, vec![5, 12, 63, 130, 199]);

        // 2. PIE `WorldSnapshot` preserves custom gameplay components (`Health`) across simulation mutations!
        let (mut w_pie, _) = build_seeded_world();
        let hero = w_pie.entities().next().unwrap();
        w_pie.insert_custom(hero, Health { hp: 250 });
        let snap = w_pie.capture_snapshot();
        w_pie.get_custom_mut::<Health>(hero).unwrap().hp = 10;
        w_pie.restore_snapshot(snap);
        assert_eq!(w_pie.get_custom::<Health>(hero), Some(&Health { hp: 250 }));

        // 3. `ParallelWaveSchedule` groups non-conflicting readers (`CapturePrev`, `Audio`, `RenderCull`) into Wave 0
        //    and places `PhysicsIntegration` into Wave 1, matching sequential `DeterministicSchedule` bit-for-bit!
        let (mut w_seq, mut seq_sched) = build_seeded_world();
        let (mut w_par, _) = build_seeded_world();
        let mut par_sched = ParallelWaveSchedule::new();
        par_sched
            .add_system(CapturePreviousTransformSystem)
            .add_system(AcousticOcclusionSystem::default())
            .add_system(RenderCullAndSortSystem::default())
            .add_system(PhysicsIntegrationSystem);
        assert_eq!(par_sched.wave_count(), 2);
        let pool = JobPool::new(4);
        for _ in 0..60 {
            seq_sched.step(&mut w_seq, 1.0 / 60.0);
            par_sched.step_parallel(&mut w_par, &pool, 1.0 / 60.0);
        }
        assert_eq!(w_seq.state_hash(), w_par.state_hash());

        // 4. `ArchetypeStorage` O(1) swap-remove & 4-wide `Vec3x4` SIMD velocity integration!
        let mut arch = ArchetypeStorage::new();
        for i in 0..10u32 {
            arch.upsert_kinematic_renderable(
                Entity {
                    index: i,
                    generation: 1,
                },
                Transform::from_xyz(i as f32, 0.0, 0.0),
                Some(Velocity::from_linear(Vec3::new(2.0, 1.0, 0.0))),
                None,
            );
        }
        assert!(arch.remove(Entity {
            index: 3,
            generation: 1
        }));
        assert_eq!(arch.step_all_kinematic_simd4(0.5), 9);

        // 5. `HierarchyPropagateSystem` cascades 3-level TRS (`root -> turret -> barrel`) and blocks cycles!
        let mut h_world = World::new();
        let chassis = h_world.spawn();
        let turret = h_world.spawn();
        let barrel = h_world.spawn();
        h_world.transforms.insert(
            chassis,
            Transform::from_xyz(10.0, 2.0, 0.0).with_uniform_scale(2.0),
        );
        h_world.local_transforms.insert(
            turret,
            LocalTransform(
                Transform::from_xyz(0.0, 1.0, 0.0).with_rotation_y(std::f32::consts::FRAC_PI_2),
            ),
        );
        h_world
            .local_transforms
            .insert(barrel, LocalTransform::from_xyz(0.0, 0.0, -3.0));
        assert!(h_world.set_parent(turret, chassis));
        assert!(h_world.set_parent(barrel, turret));
        // Rejects multi-hop cycle `chassis -> barrel` (`chassis -> turret -> barrel -> chassis`)!
        assert!(!h_world.set_parent(chassis, barrel));

        let mut h_sys = HierarchyPropagateSystem::new();
        h_sys.run(&mut h_world, 1.0 / 60.0);
        let barrel_world = h_world.transforms.get(barrel).unwrap();
        // chassis `(10, 2, 0)` scale `2` -> turret at `(10, 4, 0)` rotated `+90° Y` -> barrel `(0, 0, -3)` * scale `2` rotated `+90° Y` = `(-6, 0, 0)` -> `(4, 4, 0)`!
        assert!((barrel_world.position.x - 4.0).abs() < 1e-4);
        assert!((barrel_world.position.y - 4.0).abs() < 1e-4);
        assert!(barrel_world.position.z.abs() < 1e-4);
    }

    #[test]
    fn stale_generation_insert_leaves_live_component() {
        let mut world = World::new();
        let first = world.spawn();
        world
            .transforms
            .insert_tracked(first, Transform::from_xyz(1.0, 0.0, 0.0), 0);
        assert!(world.despawn(first));
        let second = world.spawn();
        assert_eq!(second.index, first.index);
        assert_ne!(second.generation, first.generation);
        world
            .transforms
            .insert_tracked(second, Transform::from_xyz(2.0, 0.0, 0.0), 1);
        world
            .transforms
            .insert_tracked(first, Transform::from_xyz(9.0, 0.0, 0.0), 2);
        assert_eq!(world.transforms.get(second).unwrap().position.x, 2.0);
        assert!(world.transforms.get(first).is_none());
    }

    #[test]
    fn parentless_local_transform_moves_children_on_second_edit() {
        let mut world = World::new();
        let root = world.spawn();
        let child = world.spawn();
        world
            .local_transforms
            .insert(root, LocalTransform::from_xyz(1.0, 0.0, 0.0));
        world
            .local_transforms
            .insert(child, LocalTransform::from_xyz(0.0, 2.0, 0.0));
        assert!(world.set_parent(child, root));
        world.propagate_hierarchy();
        world
            .local_transforms
            .insert(root, LocalTransform::from_xyz(5.0, 0.0, 0.0));
        world.propagate_hierarchy();
        assert!((world.transforms.get(root).unwrap().position.x - 5.0).abs() < 1e-4);
        assert!((world.transforms.get(child).unwrap().position.x - 5.0).abs() < 1e-4);
        assert!((world.transforms.get(child).unwrap().position.y - 2.0).abs() < 1e-4);
    }

    #[test]
    fn snapshot_restores_resources_and_hash_includes_audio() {
        #[derive(Clone, Debug, PartialEq)]
        struct Ammo(u32);
        let mut world = World::new();
        let e = world.spawn();
        world.audio_emitters.insert(
            e,
            AudioEmitter {
                bus_id: 3,
                gain_db: -6.0,
                occluded: false,
                attenuation: 0.5,
            },
        );
        world.insert_resource(Ammo(4));
        let hash_a = world.state_hash();
        let snap = world.capture_snapshot();
        world.resource_mut::<Ammo>().unwrap().0 = 9;
        world.audio_emitters.get_mut(e).unwrap().gain_db = 0.0;
        assert_ne!(world.state_hash(), hash_a);
        world.restore_snapshot(snap);
        assert_eq!(world.resource::<Ammo>(), Some(&Ammo(4)));
        assert_eq!(world.state_hash(), hash_a);
    }

    #[test]
    fn wind_shear_anchors_roots_and_preserves_y_for_all_vertices() {
        let tr = Transform {
            position: Vec3::new(12.0, 4.5, -7.0),
            rotation: Quat::from_rotation_y(0.85),
            scale: Vec3::new(1.2, 1.1, 0.9),
        };
        let m = tr.to_matrix();
        let base_3x4 = [
            [m.cols[0][0], m.cols[1][0], m.cols[2][0], m.cols[3][0]],
            [m.cols[0][1], m.cols[1][1], m.cols[2][1], m.cols[3][1]],
            [m.cols[0][2], m.cols[1][2], m.cols[2][2], m.cols[3][2]],
        ];
        let ws = WindShear {
            shear_xz: [0.14, -0.09],
            prev_shear_xz: [0.0, 0.0],
            base_y: 4.5,
        };
        let sheared = ws.apply_to_3x4(base_3x4, ws.shear_xz);
        let eval = |mat: [[f32; 4]; 3], v: [f32; 3]| -> [f32; 3] {
            [
                mat[0][0] * v[0] + mat[0][1] * v[1] + mat[0][2] * v[2] + mat[0][3],
                mat[1][0] * v[0] + mat[1][1] * v[1] + mat[1][2] * v[2] + mat[1][3],
                mat[2][0] * v[0] + mat[2][1] * v[1] + mat[2][2] * v[2] + mat[2][3],
            ]
        };
        // Wide ground-level bush edge at local (3.0, 0.0, -2.5): stays 100% locked to soil!
        let root_base = eval(base_3x4, [3.0, 0.0, -2.5]);
        let root_sheared = eval(sheared, [3.0, 0.0, -2.5]);
        assert!((root_sheared[0] - root_base[0]).abs() < 1e-5);
        assert!((root_sheared[1] - root_base[1]).abs() < 1e-5);
        assert!((root_sheared[2] - root_base[2]).abs() < 1e-5);

        // Canopy vertex 6.0 m above ground: pure horizontal shift, EXACT zero vertical change!
        let top_base = eval(base_3x4, [-2.5, 6.0, 1.5]);
        let top_sheared = eval(sheared, [-2.5, 6.0, 1.5]);
        let h = top_base[1] - ws.base_y;
        assert!((top_sheared[1] - top_base[1]).abs() < 1e-5);
        assert!((top_sheared[0] - (top_base[0] + ws.shear_xz[0] * h)).abs() < 1e-4);
        assert!((top_sheared[2] - (top_base[2] + ws.shear_xz[1] * h)).abs() < 1e-4);
    }

    #[test]
    fn state_hash_orders_custom_columns_deterministically_by_type_name() {
        #[derive(Clone, Debug)]
        #[allow(dead_code)]
        struct Zeta(u32);
        #[derive(Clone, Debug)]
        #[allow(dead_code)]
        struct Alpha(u32);

        let mut world_a = World::new();
        let ea = world_a.spawn();
        world_a.insert_custom(ea, Zeta(7));
        world_a.insert_custom(ea, Alpha(3));

        let mut world_b = World::new();
        let eb = world_b.spawn();
        world_b.insert_custom(eb, Alpha(3));
        world_b.insert_custom(eb, Zeta(7));

        let hash_a = world_a.state_hash();
        assert_eq!(hash_a, world_b.state_hash());
        world_b.insert_custom(eb, Alpha(4));
        assert_ne!(hash_a, world_b.state_hash());
    }

    #[test]
    fn archetype_remove_stale_handle_preserves_live_entity_location() {
        let mut arch = ArchetypeStorage::new();
        let live = Entity {
            index: 2,
            generation: 2,
        };
        let stale = Entity {
            index: 2,
            generation: 1,
        };
        arch.upsert_kinematic_renderable(
            live,
            Transform::from_xyz(1.0, 2.0, 3.0),
            Some(Velocity::from_linear(Vec3::X)),
            None,
        );
        // Removing a stale handle at the same slot must return false AND keep `live` removable!
        assert!(!arch.remove(stale));
        assert!(arch.remove(live));
        assert!(!arch.remove(live));
    }

    #[test]
    fn sparse_set_ghost_recovery_stable_id_collision_events_iter_and_copy_reconcile() {
        #[derive(Debug, PartialEq)]
        struct Ping(u32);

        // 1. Newer generation evicts a stale ghost instead of bricking the slot permanently.
        let mut set = SparseSet::<u32>::new();
        let stale = Entity {
            index: 4,
            generation: 1,
        };
        let live = Entity {
            index: 4,
            generation: 2,
        };
        set.insert_tracked(stale, 11, 1);
        set.insert_tracked(live, 22, 2);
        assert_eq!(set.get(live), Some(&22));
        assert_eq!(set.get(stale), None);
        // Stale insert after live must still be ignored.
        set.insert_tracked(stale, 99, 3);
        assert_eq!(set.get(live), Some(&22));

        // 2. Duplicate `StableId` collision: despawning older entity never deletes newer entity's id.
        let mut world = World::new();
        let sid = StableId::from_path("hero.spawn");
        let e1 = world.spawn_with_stable_id(sid);
        let e2 = world.spawn_with_stable_id(sid);
        assert_eq!(world.resolve_stable_id(sid), Some(e2));
        assert!(world.despawn(e1));
        assert_eq!(world.resolve_stable_id(sid), Some(e2));

        // 3. Zero-alloc `read_events_iter` yields identical events to `read_events`.
        world.send_event(Ping(7));
        world.send_event(Ping(9));
        let iter_vals: Vec<u32> = world.read_events_iter::<Ping>().map(|p| p.0).collect();
        assert_eq!(iter_vals, vec![7, 9]);

        // 4. `copy_entity_state_from` reconciles `Parent`/`Children` and `StableId` removal.
        let mut src = World::new();
        let p = src.spawn();
        let c = src.spawn();
        assert!(src.set_parent(c, p));

        let mut dst = World::from_snapshot(src.capture_snapshot());
        let extra_sid = StableId::from_path("temp.child");
        dst.stable_ids.insert(extra_sid, c);
        dst.entity_stable_ids.insert_tracked(c, extra_sid, 0);
        // Remove parent in `src` and copy `c` into `dst`: `p`'s `Children` and `c`'s stale `StableId` must be cleared!
        src.parents.remove(c);
        dst.copy_entity_state_from(&src, c);
        assert!(dst.parents.get(c).is_none());
        assert!(!dst.children.get(p).is_some_and(|ch| ch.0.contains(&c)));
        assert_eq!(dst.resolve_stable_id(extra_sid), None);
    }

    #[test]
    fn query_filtered_bitset_matches_mask_across_multiword_sparse_world_and_in_place_systems() {
        #[derive(Clone, Debug, PartialEq)]
        struct Tag(u32);

        let mut world = World::new();
        let mut all_entities = Vec::new();
        for i in 0..160u32 {
            let e = world.spawn();
            all_entities.push(e);
            if i % 2 == 0 {
                world
                    .transforms
                    .insert(e, Transform::from_xyz(i as f32, 0.0, -20.0));
            }
            if i % 3 == 0 {
                world.renderables.insert(
                    e,
                    Renderable {
                        meshlet_asset_id: i,
                        material_slot: 0,
                        cast_shadows: true,
                        visible: true,
                        culled: false,
                    },
                );
            }
            if i % 5 == 0 {
                world.audio_emitters.insert(
                    e,
                    AudioEmitter {
                        bus_id: 1,
                        gain_db: 0.0,
                        occluded: false,
                        attenuation: 1.0,
                    },
                );
            }
            if i % 7 == 0 {
                world.point_lights.insert(e, PointLight::default());
            }
            if i % 11 == 0 {
                world.insert_custom(e, Tag(i));
            }
        }
        // Despawn every 13th entity to exercise holes across 3 presence_words.
        for (i, &e) in all_entities.iter().enumerate() {
            if i % 13 == 0 {
                world.despawn(e);
            }
        }

        let filters = [
            ArchetypeFilter::new()
                .with(ArchetypeMask::TRANSFORM | ArchetypeMask::RENDERABLE)
                .without(ArchetypeMask::AUDIO),
            ArchetypeFilter::new()
                .with(ArchetypeMask::CUSTOM)
                .without(ArchetypeMask::LIGHT),
            ArchetypeFilter::new()
                .with(ArchetypeMask::LIGHT | ArchetypeMask::TRANSFORM)
                .without(ArchetypeMask::CUSTOM),
            ArchetypeFilter::new().without(ArchetypeMask::AUDIO | ArchetypeMask::RENDERABLE),
            ArchetypeFilter::new()
                .with(ArchetypeMask::TRANSFORM)
                .without(ArchetypeMask::TRANSFORM),
        ];

        for filter in filters {
            let fast: Vec<Entity> = world.query_filtered(filter).collect();
            let expected: Vec<Entity> = world
                .entities()
                .filter(|&e| filter.matches(world.entity_archetype_mask(e)))
                .collect();
            assert_eq!(fast, expected, "mismatch for filter {filter:?}");
        }

        // Verify AcousticOcclusionSystem::execute_in_place & HierarchyPropagateSystem::execute_in_place.
        let ac = AcousticOcclusionSystem::default();
        assert!(ac.execute_in_place(&mut world, 1.0 / 60.0));
        for (e, em) in world.audio_emitters.iter() {
            if world.transforms.contains(e) {
                assert!(em.occluded);
                assert!(em.attenuation < 1.0);
            }
        }
        let hp = HierarchyPropagateSystem::new();
        assert!(hp.execute_in_place(&mut world, 1.0 / 60.0));
    }
}
