//! Generational `Entity` handles, `Component` marker trait, `O(1)` swap-remove bitset
//! `SparseSet<T>` storage, multi-column joins, and type-erased custom columns (`ENT-001`..`ENT-007`).

use std::any::Any;
use std::fmt;

use monorok_core::{Fnv64Hasher, GenerationId};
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

pub(crate) trait ErasedColumn: fmt::Debug + Send + Sync {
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
