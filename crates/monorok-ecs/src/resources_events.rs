//! Bevy-compatible typed singleton `ResourceStore`, double-buffered `Events<E>` queues (`ENT-008`),
//! and `ArchetypeFilter` (`With` / `Without`) query predicates (`ENT-010`).

use std::any::{Any, TypeId};
use std::collections::BTreeMap;
use std::fmt;

use crate::ArchetypeMask;

/// Blanket trait implemented automatically for thread-safe cloneable debuggable singleton resources (`ENT-008`).
///
/// `Clone` is required so [`crate::WorldSnapshot`] can restore score, ammo, and cooldown resources on rewind.
pub trait Resource: Any + Send + Sync + fmt::Debug + Clone {}
impl<T: Any + Send + Sync + fmt::Debug + Clone> Resource for T {}

trait ErasedResource: Send + Sync + fmt::Debug {
    fn as_any(&self) -> &(dyn Any + 'static);
    fn as_any_mut(&mut self) -> &mut (dyn Any + 'static);
    fn into_any(self: Box<Self>) -> Box<dyn Any + Send + Sync>;
    fn clone_box(&self) -> Box<dyn ErasedResource + 'static>;
}

impl<T: Resource> ErasedResource for T {
    fn as_any(&self) -> &(dyn Any + 'static) {
        self
    }

    fn as_any_mut(&mut self) -> &mut (dyn Any + 'static) {
        self
    }

    fn into_any(self: Box<Self>) -> Box<dyn Any + Send + Sync> {
        self
    }

    fn clone_box(&self) -> Box<dyn ErasedResource + 'static> {
        Box::new(self.clone())
    }
}

/// Blanket trait implemented automatically for typed frame events/messages (`ENT-008`).
pub trait Event: Any + Send + Sync + fmt::Debug {}
impl<T: Any + Send + Sync + fmt::Debug> Event for T {}

/// Type-indexed singleton resource map owned by [`crate::World`] (`ENT-008`).
#[derive(Default)]
pub struct ResourceStore {
    map: BTreeMap<TypeId, Box<dyn ErasedResource>>,
}

impl Clone for ResourceStore {
    fn clone(&self) -> Self {
        Self {
            map: self
                .map
                .iter()
                .map(|(k, v)| {
                    let erased: &dyn ErasedResource = v.as_ref();
                    (*k, erased.clone_box())
                })
                .collect(),
        }
    }
}

impl fmt::Debug for ResourceStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ResourceStore")
            .field("count", &self.map.len())
            .finish()
    }
}

impl ResourceStore {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            map: BTreeMap::new(),
        }
    }

    pub fn insert<R: Resource>(&mut self, value: R) {
        self.map.insert(TypeId::of::<R>(), Box::new(value));
    }

    #[must_use]
    pub fn get<R: Resource>(&self) -> Option<&R> {
        let erased: &dyn ErasedResource = self.map.get(&TypeId::of::<R>())?.as_ref();
        erased.as_any().downcast_ref::<R>()
    }

    #[must_use]
    pub fn get_mut<R: Resource>(&mut self) -> Option<&mut R> {
        let erased: &mut dyn ErasedResource = self.map.get_mut(&TypeId::of::<R>())?.as_mut();
        erased.as_any_mut().downcast_mut::<R>()
    }

    pub fn remove<R: Resource>(&mut self) -> Option<R> {
        let boxed = self.map.remove(&TypeId::of::<R>())?;
        boxed.into_any().downcast::<R>().ok().map(|b| *b)
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.map.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }
}

/// Double-buffered frame event queue retaining events for 2 frames so readers in any stage observe
/// every emitted event without missed-frame races (`ENT-008`).
#[derive(Debug)]
pub struct Events<E> {
    previous_frame: Vec<E>,
    current_frame: Vec<E>,
}

impl<E> Default for Events<E> {
    fn default() -> Self {
        Self::new()
    }
}

impl<E> Events<E> {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            previous_frame: Vec::new(),
            current_frame: Vec::new(),
        }
    }

    pub fn send(&mut self, event: E) {
        self.current_frame.push(event);
    }

    pub fn iter(&self) -> impl Iterator<Item = &E> {
        self.previous_frame.iter().chain(self.current_frame.iter())
    }

    /// Rotates `current_frame -> previous_frame` and clears `current_frame` in `O(1)` retaining capacity.
    pub fn swap_buffers(&mut self) {
        self.previous_frame.clear();
        std::mem::swap(&mut self.previous_frame, &mut self.current_frame);
    }

    pub fn clear(&mut self) {
        self.previous_frame.clear();
        self.current_frame.clear();
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.previous_frame.len() + self.current_frame.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

trait ErasedEventQueue: Send + Sync {
    fn as_any(&self) -> &dyn Any;
    fn as_any_mut(&mut self) -> &mut dyn Any;
    fn swap_buffers(&mut self);
    fn clear(&mut self);
}

impl<E: Event> ErasedEventQueue for Events<E> {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }

    fn swap_buffers(&mut self) {
        Self::swap_buffers(self);
    }

    fn clear(&mut self) {
        Self::clear(self);
    }
}

/// Type-indexed double-buffered event bus owned by [`crate::World`] (`ENT-008`).
#[derive(Default)]
pub struct EventBus {
    queues: BTreeMap<TypeId, Box<dyn ErasedEventQueue>>,
}

impl fmt::Debug for EventBus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("EventBus")
            .field("channel_count", &self.queues.len())
            .finish()
    }
}

impl EventBus {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            queues: BTreeMap::new(),
        }
    }

    pub fn send<E: Event>(&mut self, event: E) {
        let slot = self
            .queues
            .entry(TypeId::of::<E>())
            .or_insert_with(|| Box::new(Events::<E>::new()));
        if let Some(typed) = slot.as_mut().as_any_mut().downcast_mut::<Events<E>>() {
            typed.send(event);
        }
    }

    #[must_use]
    pub fn channel<E: Event>(&self) -> Option<&Events<E>> {
        self.queues
            .get(&TypeId::of::<E>())?
            .as_ref()
            .as_any()
            .downcast_ref::<Events<E>>()
    }

    #[must_use]
    pub fn channel_mut<E: Event>(&mut self) -> Option<&mut Events<E>> {
        self.queues
            .get_mut(&TypeId::of::<E>())?
            .as_mut()
            .as_any_mut()
            .downcast_mut::<Events<E>>()
    }

    pub fn swap_all_buffers(&mut self) {
        for q in self.queues.values_mut() {
            q.swap_buffers();
        }
    }

    pub fn clear_all(&mut self) {
        for q in self.queues.values_mut() {
            q.clear();
        }
    }
}

/// Bitmask inclusion (`with_mask`) and exclusion (`without_mask`) filter mirroring Bevy's
/// `(With<A>, Without<B>)` query combinators (`ENT-010`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ArchetypeFilter {
    pub with_mask: u16,
    pub without_mask: u16,
}

impl ArchetypeFilter {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            with_mask: 0,
            without_mask: 0,
        }
    }

    #[must_use]
    pub const fn with(mut self, mask: u16) -> Self {
        self.with_mask |= mask;
        self
    }

    #[must_use]
    pub const fn without(mut self, mask: u16) -> Self {
        self.without_mask |= mask;
        self
    }

    #[must_use]
    pub const fn matches(self, mask: ArchetypeMask) -> bool {
        (mask.0 & self.with_mask) == self.with_mask && (mask.0 & self.without_mask) == 0
    }
}
