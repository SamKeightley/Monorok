#![forbid(unsafe_code)]
//! `monorok-core`: Zero-dependency deterministic primitives, typed generational handles,
//! per-frame linear & pool allocators, right-handed Y-up 3D math (`Vec2`, `Vec3`, `Vec4`,
//! `Quat`, `Mat4` with reverse-Z infinite projection), structured logging, and 64-bit FNV-1a
//! state hashing.
//!
//! # Coordinate Convention (`MATH-002`, `REN-005`)
//! Monorok uses a **right-handed, +Y up, -Z forward** world and view coordinate system in
//! metres (matching glTF 2.0), paired with **reverse-Z (`[1.0, 0.0]`) infinite far-plane**
//! clip-space projection for uniform floating-point depth precision across large worlds.

pub mod fixed_math;
pub mod jobs;
pub mod profiler;
pub mod spatial2d;
pub mod world_pos;

pub use fixed_math::{Fix32, FixVec2};
pub use jobs::{ComponentAccess, JobPool, TaskGraph, TaskGraphError, TaskId};
pub use profiler::{
    FrameTelemetrySummary, MemoryBudgetTracker, ProfileSpan, Profiler, SubsystemMemoryStats,
};
pub use spatial2d::{
    point_in_triangle_2d, segment_intersection_2d, world_to_screen_px, Camera2D, CameraRig3D,
    CameraRigMode3D, Circle, Color, Ease, Rect, ViewportRay,
};
pub use world_pos::{det_cos, det_sin, WorldPos64};

use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::error::Error;
use std::fmt;
use std::hash::{Hash, Hasher};
use std::marker::PhantomData;
use std::ops::{Add, AddAssign, Div, Mul, MulAssign, Neg, Sub, SubAssign};

// ============================================================================
// Canonical Render & Atmospheric Mode Enums (`REN-004`, `REN-M08`, `REN-M09`)
// ============================================================================

/// Signature Monorok art-direction resolve mode applied atop hardware ray-traced lighting (`REN-M09`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ArtStyleMode {
    /// Crisp zero-smear photorealistic ray-traced resolve.
    #[default]
    Physical = 0,
    /// Anisotropic 4-sector Kuwahara painterly brushstroke resolve (*Kyprianidis et al. 2009*).
    PainterlyKuwahara = 1,
    /// Stylized cel-banded luminance + depth/normal ink outlines preserving real RT bounce & caustics.
    PhysicalCelInk = 2,
    /// 16-bit blue-noise ordered dither + dark-fantasy quantized palette.
    RetroBlueNoiseDither = 3,
}

impl ArtStyleMode {
    pub const ALL: [Self; 4] = [
        Self::Physical,
        Self::PainterlyKuwahara,
        Self::PhysicalCelInk,
        Self::RetroBlueNoiseDither,
    ];

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Physical => "PHYSICAL RT",
            Self::PainterlyKuwahara => "PAINTERLY OIL",
            Self::PhysicalCelInk => "PHYSICAL CEL+INK",
            Self::RetroBlueNoiseDither => "16-BIT DITHER",
        }
    }

    #[must_use]
    pub const fn next(self) -> Self {
        match self {
            Self::Physical => Self::PainterlyKuwahara,
            Self::PainterlyKuwahara => Self::PhysicalCelInk,
            Self::PhysicalCelInk => Self::RetroBlueNoiseDither,
            Self::RetroBlueNoiseDither => Self::Physical,
        }
    }

    #[must_use]
    pub const fn prev(self) -> Self {
        match self {
            Self::Physical => Self::RetroBlueNoiseDither,
            Self::PainterlyKuwahara => Self::Physical,
            Self::PhysicalCelInk => Self::PainterlyKuwahara,
            Self::RetroBlueNoiseDither => Self::PhysicalCelInk,
        }
    }
}

/// Display tonemapping curve selected in post-processing and [`SceneEnvironment`](ArtStyleMode) (`REN-004`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum DisplayTonemap {
    /// Troy Sobotka `AgX` neutral filmic curve (preserves highlight hue without clipping).
    AgxNeutral = 0,
    /// `AgX` Punchy look transform (`1.22` contrast power + `1.25×` chroma saturation).
    #[default]
    AgxPunchy = 1,
    /// Stephen Hill ACES-Fitted RRT + ODT curve.
    AcesFitted = 2,
}

impl DisplayTonemap {
    pub const ALL: [Self; 3] = [Self::AgxNeutral, Self::AgxPunchy, Self::AcesFitted];

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::AgxNeutral => "AGX NEUTRAL",
            Self::AgxPunchy => "AGX PUNCHY",
            Self::AcesFitted => "ACES FITTED",
        }
    }

    #[must_use]
    pub const fn next(self) -> Self {
        match self {
            Self::AgxNeutral => Self::AgxPunchy,
            Self::AgxPunchy => Self::AcesFitted,
            Self::AcesFitted => Self::AgxNeutral,
        }
    }
}

/// Dynamic procedural GPU weather & atmospheric preset packed into bits `6..=15` of
/// `GpuAaaaFrameUniforms::counts_and_flags[3]` (`REN-M08`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum WeatherMode {
    #[default]
    Clear = 0,
    GoldenHour = 1,
    OvercastFog = 2,
    HeavyRain = 3,
    Thunderstorm = 4,
    SnowBlizzard = 5,
}

impl WeatherMode {
    pub const ALL: [Self; 6] = [
        Self::Clear,
        Self::GoldenHour,
        Self::OvercastFog,
        Self::HeavyRain,
        Self::Thunderstorm,
        Self::SnowBlizzard,
    ];

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Clear => "CLEAR SKY",
            Self::GoldenHour => "GOLDEN HOUR",
            Self::OvercastFog => "OVERCAST FOG",
            Self::HeavyRain => "HEAVY RAIN",
            Self::Thunderstorm => "THUNDERSTORM",
            Self::SnowBlizzard => "SNOW BLIZZARD",
        }
    }

    #[must_use]
    pub const fn next(self) -> Self {
        match self {
            Self::Clear => Self::GoldenHour,
            Self::GoldenHour => Self::OvercastFog,
            Self::OvercastFog => Self::HeavyRain,
            Self::HeavyRain => Self::Thunderstorm,
            Self::Thunderstorm => Self::SnowBlizzard,
            Self::SnowBlizzard => Self::Clear,
        }
    }

    #[must_use]
    pub const fn prev(self) -> Self {
        match self {
            Self::Clear => Self::SnowBlizzard,
            Self::GoldenHour => Self::Clear,
            Self::OvercastFog => Self::GoldenHour,
            Self::HeavyRain => Self::OvercastFog,
            Self::Thunderstorm => Self::HeavyRain,
            Self::SnowBlizzard => Self::Thunderstorm,
        }
    }

    /// Packs `weatherMode` (`bits 6..=8`) and quantized `intensity` in `[0.0, 1.0]` (`bits 9..=15`).
    #[must_use]
    pub fn pack_flags(self, intensity: f32) -> u32 {
        let mode_bits = (self as u32) & 0x7;
        let int_7bit = ((intensity.clamp(0.0, 1.0) * 127.0).round() as u32) & 0x7F;
        (mode_bits << 6) | (int_7bit << 9)
    }
}

// ============================================================================
// Fixed-Timestep Clock (`PLAT-005`, `PHY-003`)
// ============================================================================

/// Fixed-timestep simulation clock with sub-tick interpolation overstep `alpha`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FixedClock {
    pub tick: u64,
    pub dt_nanos: u64,
    accumulator_nanos: u64,
}

impl FixedClock {
    /// Standard 60 Hz fixed simulation step (`16,666,667` ns).
    pub const HZ_60_NANOS: u64 = 16_666_667;
    /// High-frequency 120 Hz fixed simulation step (`8,333,333` ns).
    pub const HZ_120_NANOS: u64 = 8_333_333;

    #[must_use]
    pub const fn new(dt_nanos: u64) -> Self {
        Self {
            tick: 0,
            dt_nanos: if dt_nanos == 0 { 1 } else { dt_nanos },
            accumulator_nanos: 0,
        }
    }

    /// Fixed delta time in seconds (`f32`).
    #[must_use]
    pub fn dt_seconds(&self) -> f32 {
        (self.dt_nanos as f64 / 1_000_000_000.0) as f32
    }

    /// Sub-frame interpolation factor in `[0.0, 1.0)` for decoupled variable-rate rendering (`PHY-003`).
    #[must_use]
    pub fn alpha(&self) -> f32 {
        ((self.accumulator_nanos as f64) / (self.dt_nanos as f64)).clamp(0.0, 0.999_999) as f32
    }

    /// Remaining unconsumed wall-clock nanoseconds in the accumulator.
    #[must_use]
    pub const fn remaining_nanos(&self) -> u64 {
        self.accumulator_nanos
    }

    /// Feeds elapsed wall-clock nanoseconds and returns how many deterministic fixed ticks to run.
    ///
    /// If `frame_nanos` exceeds `max_steps * dt_nanos` (spiral-of-death protection), excess
    /// remainder is clamped so simulation recovers cleanly without unbounded catch-up stalls.
    pub fn accumulate(&mut self, frame_nanos: u64, max_steps: u32) -> u32 {
        self.accumulator_nanos = self.accumulator_nanos.saturating_add(frame_nanos);
        let mut steps = 0;
        while self.accumulator_nanos >= self.dt_nanos && steps < max_steps {
            self.accumulator_nanos -= self.dt_nanos;
            self.tick += 1;
            steps += 1;
        }
        if steps == max_steps && self.accumulator_nanos >= self.dt_nanos {
            self.accumulator_nanos %= self.dt_nanos;
        }
        steps
    }

    pub const fn advance_single_tick(&mut self) {
        self.tick += 1;
    }
}

impl Default for FixedClock {
    fn default() -> Self {
        Self::new(Self::HZ_60_NANOS)
    }
}

// ============================================================================
// Generational Handles & Stable IDs (`HND-001`..`HND-004`)
// ============================================================================

/// Untyped 64-bit generational identifier (`index` + non-zero `generation`, `HND-001`).
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct GenerationId {
    pub index: u32,
    pub generation: u32,
}

impl GenerationId {
    /// Packs `index` (low 32 bits) and `generation` (high 32 bits) into a single `u64` (`HND-001`).
    #[must_use]
    pub const fn to_u64(self) -> u64 {
        ((self.generation as u64) << 32) | (self.index as u64)
    }

    /// Unpacks a `u64` into a `GenerationId`, returning `None` if `generation == 0`.
    #[must_use]
    pub const fn from_u64(packed: u64) -> Option<Self> {
        let generation = (packed >> 32) as u32;
        if generation == 0 {
            return None;
        }
        let index = packed as u32;
        Some(Self { index, generation })
    }
}

impl fmt::Debug for GenerationId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Id({}:g{})", self.index, self.generation)
    }
}

/// Strongly typed, zero-runtime-cost generational handle (`HND-003`).
///
/// Uses covariant `PhantomData<fn() -> T>` so `Handle<T>` implements `Copy`, `Eq`, `Ord`,
/// `Hash`, `Send`, and `Sync` unconditionally regardless of `T`'s bounds.
pub struct Handle<T> {
    id: GenerationId,
    _marker: PhantomData<fn() -> T>,
}

impl<T> Handle<T> {
    #[must_use]
    pub const fn from_raw(id: GenerationId) -> Self {
        Self {
            id,
            _marker: PhantomData,
        }
    }

    #[must_use]
    pub const fn id(self) -> GenerationId {
        self.id
    }

    #[must_use]
    pub const fn index(self) -> u32 {
        self.id.index
    }

    #[must_use]
    pub const fn generation(self) -> u32 {
        self.id.generation
    }

    /// Converts into a type-tagged `RawHandle` safe for crossing the script boundary (`HND-003`).
    #[must_use]
    pub const fn into_tagged_raw(self, type_tag: u32) -> RawHandle {
        RawHandle {
            packed: self.id.to_u64(),
            type_tag,
        }
    }
}

impl<T> Clone for Handle<T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for Handle<T> {}

impl<T> PartialEq for Handle<T> {
    fn eq(&self, other: &Self) -> bool {
        self.id == other.id
    }
}

impl<T> Eq for Handle<T> {}

impl<T> PartialOrd for Handle<T> {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl<T> Ord for Handle<T> {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.id.cmp(&other.id)
    }
}

impl<T> Hash for Handle<T> {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.id.hash(state);
    }
}

impl<T> fmt::Debug for Handle<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Handle({}:g{})", self.id.index, self.id.generation)
    }
}

/// Error returned when validating a boundary `RawHandle` (`GEN-010`, `HND-002`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HandleError {
    NullGeneration,
    TypeTagMismatch { expected: u32, actual: u32 },
}

impl fmt::Display for HandleError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NullGeneration => write!(
                f,
                "invalid handle with generation 0 (uninitialized or cleared script handle)"
            ),
            Self::TypeTagMismatch { expected, actual } => write!(
                f,
                "handle type tag mismatch: expected 0x{expected:08X}, got 0x{actual:08X}"
            ),
        }
    }
}

impl Error for HandleError {}

/// Type-tagged 64-bit handle representation for scripting and FFI boundaries (`HND-003`, `SCR-003`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct RawHandle {
    pub packed: u64,
    pub type_tag: u32,
}

impl RawHandle {
    /// Validates both the type tag and non-zero generation before rehydrating `Handle<T>`.
    ///
    /// # Errors
    /// Returns [`HandleError::TypeTagMismatch`] if `type_tag != expected_tag` or
    /// [`HandleError::NullGeneration`] if the packed generation is zero.
    pub const fn validate_into<T>(self, expected_tag: u32) -> Result<Handle<T>, HandleError> {
        if self.type_tag != expected_tag {
            return Err(HandleError::TypeTagMismatch {
                expected: expected_tag,
                actual: self.type_tag,
            });
        }
        match GenerationId::from_u64(self.packed) {
            Some(id) => Ok(Handle::from_raw(id)),
            None => Err(HandleError::NullGeneration),
        }
    }
}

/// Run-independent 128-bit persistent identifier for scenes, prefabs, save games, and assets (`HND-004`, `AST-004`).
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct StableId(pub u128);

impl StableId {
    #[must_use]
    pub const fn from_u128(raw: u128) -> Self {
        Self(raw)
    }

    /// Deterministically derives a 128-bit `StableId` from a canonical path or logical name.
    #[must_use]
    pub fn from_path(canonical_path: &str) -> Self {
        let mut hi = Fnv64Hasher::new();
        hi.write_str("monorok.stable_id.hi:");
        hi.write_str(canonical_path);

        let mut lo = Fnv64Hasher::new();
        lo.write_str("monorok.stable_id.lo:");
        lo.write_str(canonical_path);

        let packed = (u128::from(hi.finish()) << 64) | u128::from(lo.finish());
        Self(if packed == 0 { 1 } else { packed })
    }
}

impl fmt::Debug for StableId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "StableId(0x{:032X})", self.0)
    }
}

impl fmt::Display for StableId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:032x}", self.0)
    }
}

// ============================================================================
// Generational Arenas (`Arena<T>`, `TypedArena<T>`)
// ============================================================================

#[derive(Clone, Debug)]
struct ArenaSlot<T> {
    generation: u32,
    value: Option<T>,
}

/// Deterministic generational arena using a min-heap (`O(log N)`) to recycle lowest free indices first.
#[derive(Clone, Debug)]
pub struct Arena<T> {
    slots: Vec<ArenaSlot<T>>,
    free_indices: BinaryHeap<Reverse<u32>>,
    len: usize,
}

impl<T> Default for Arena<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> Arena<T> {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            slots: Vec::new(),
            free_indices: BinaryHeap::new(),
            len: 0,
        }
    }

    #[must_use]
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            slots: Vec::with_capacity(capacity),
            free_indices: BinaryHeap::new(),
            len: 0,
        }
    }

    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn insert(&mut self, value: T) -> GenerationId {
        self.len += 1;
        if let Some(Reverse(index)) = self.free_indices.pop() {
            let slot = &mut self.slots[index as usize];
            slot.value = Some(value);
            GenerationId {
                index,
                generation: slot.generation,
            }
        } else {
            let index = self.slots.len() as u32;
            self.slots.push(ArenaSlot {
                generation: 1,
                value: Some(value),
            });
            GenerationId {
                index,
                generation: 1,
            }
        }
    }

    pub fn remove(&mut self, id: GenerationId) -> Option<T> {
        let slot = self.slots.get_mut(id.index as usize)?;
        if slot.generation != id.generation || slot.value.is_none() {
            return None;
        }
        let removed = slot.value.take();
        slot.generation = slot.generation.wrapping_add(1).max(1);
        self.len -= 1;
        self.free_indices.push(Reverse(id.index));
        removed
    }

    #[must_use]
    pub fn contains(&self, id: GenerationId) -> bool {
        self.get(id).is_some()
    }

    #[must_use]
    pub fn get(&self, id: GenerationId) -> Option<&T> {
        let slot = self.slots.get(id.index as usize)?;
        if slot.generation == id.generation {
            slot.value.as_ref()
        } else {
            None
        }
    }

    #[must_use]
    pub fn get_mut(&mut self, id: GenerationId) -> Option<&mut T> {
        let slot = self.slots.get_mut(id.index as usize)?;
        if slot.generation == id.generation {
            slot.value.as_mut()
        } else {
            None
        }
    }

    /// Iterates live items in deterministic ascending slot index order.
    pub fn iter(&self) -> impl Iterator<Item = (GenerationId, &T)> {
        self.slots.iter().enumerate().filter_map(|(idx, slot)| {
            slot.value.as_ref().map(|val| {
                (
                    GenerationId {
                        index: idx as u32,
                        generation: slot.generation,
                    },
                    val,
                )
            })
        })
    }

    /// Mutably iterates live items in deterministic ascending slot index order.
    pub fn iter_mut(&mut self) -> impl Iterator<Item = (GenerationId, &mut T)> {
        self.slots.iter_mut().enumerate().filter_map(|(idx, slot)| {
            let generation = slot.generation;
            slot.value.as_mut().map(|val| {
                (
                    GenerationId {
                        index: idx as u32,
                        generation,
                    },
                    val,
                )
            })
        })
    }
}

/// Strongly typed generational arena returning [`Handle<R>`] (`HND-003`).
#[derive(Debug)]
pub struct TypedArena<T, R = T> {
    inner: Arena<T>,
    _marker: PhantomData<fn() -> R>,
}

impl<T: Clone, R> Clone for TypedArena<T, R> {
    fn clone(&self) -> Self {
        Self {
            inner: self.inner.clone(),
            _marker: PhantomData,
        }
    }
}

impl<T, R> Default for TypedArena<T, R> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T, R> TypedArena<T, R> {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            inner: Arena::new(),
            _marker: PhantomData,
        }
    }

    #[must_use]
    pub const fn len(&self) -> usize {
        self.inner.len()
    }

    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }

    pub fn insert(&mut self, value: T) -> Handle<R> {
        Handle::from_raw(self.inner.insert(value))
    }

    pub fn remove(&mut self, handle: Handle<R>) -> Option<T> {
        self.inner.remove(handle.id())
    }

    #[must_use]
    pub fn get(&self, handle: Handle<R>) -> Option<&T> {
        self.inner.get(handle.id())
    }

    #[must_use]
    pub fn get_mut(&mut self, handle: Handle<R>) -> Option<&mut T> {
        self.inner.get_mut(handle.id())
    }

    pub fn iter(&self) -> impl Iterator<Item = (Handle<R>, &T)> {
        self.inner
            .iter()
            .map(|(id, value)| (Handle::from_raw(id), value))
    }
}

// ============================================================================
// Frame Arenas, Object Pools & Subsystem Memory Telemetry (`MEM-001`..`MEM-004`)
// ============================================================================

/// Subsystem allocation category reported in memory diagnostics (`MEM-003`, `MEM-004`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SubsystemTag {
    Core,
    Ecs,
    Scene,
    Physics,
    Audio,
    Render,
    Assets,
    Script,
}

/// Safe linear per-frame byte arena reset in `O(1)` each frame with zero heap churn (`MEM-001`, `GEN-008`).
#[derive(Clone, Debug)]
pub struct FrameArena {
    tag: SubsystemTag,
    buffer: Vec<u8>,
    cursor: usize,
    high_water_bytes: usize,
    resets: u64,
}

impl FrameArena {
    #[must_use]
    pub fn with_capacity(tag: SubsystemTag, capacity_bytes: usize) -> Self {
        Self {
            tag,
            buffer: vec![0u8; capacity_bytes],
            cursor: 0,
            high_water_bytes: 0,
            resets: 0,
        }
    }

    #[must_use]
    pub const fn tag(&self) -> SubsystemTag {
        self.tag
    }

    #[must_use]
    pub fn capacity_bytes(&self) -> usize {
        self.buffer.len()
    }

    #[must_use]
    pub const fn used_bytes(&self) -> usize {
        self.cursor
    }

    #[must_use]
    pub const fn high_water_bytes(&self) -> usize {
        self.high_water_bytes
    }

    #[must_use]
    pub const fn reset_count(&self) -> u64 {
        self.resets
    }

    /// Sub-allocates an aligned zeroed byte slice from the pre-allocated arena without touching the OS heap.
    pub fn alloc_aligned(&mut self, size: usize, align: usize) -> Option<&mut [u8]> {
        let effective_align = align.max(1).next_power_of_two();
        let mask = effective_align - 1;
        let aligned_start = self.cursor.checked_add(mask)? & !mask;
        let end = aligned_start.checked_add(size)?;
        if end > self.buffer.len() {
            return None;
        }
        self.cursor = end;
        if end > self.high_water_bytes {
            self.high_water_bytes = end;
        }
        let slice = &mut self.buffer[aligned_start..end];
        slice.fill(0);
        Some(slice)
    }

    /// Resets the bump cursor to zero in `O(1)` while retaining capacity for the next frame.
    pub fn reset(&mut self) {
        self.cursor = 0;
        self.resets += 1;
    }
}

/// Multi-frame ring of [`FrameArena`]s for data shared across `N` GPU frames in flight (`MEM-001`).
#[derive(Clone, Debug)]
pub struct MultiFrameArena {
    arenas: Vec<FrameArena>,
    current_slot: usize,
}

impl MultiFrameArena {
    #[must_use]
    pub fn new(tag: SubsystemTag, frames_in_flight: usize, bytes_per_frame: usize) -> Self {
        let count = frames_in_flight.max(2);
        let arenas = (0..count)
            .map(|_| FrameArena::with_capacity(tag, bytes_per_frame))
            .collect();
        Self {
            arenas,
            current_slot: 0,
        }
    }

    /// Advances to the next frame-in-flight slot and resets its linear cursor.
    pub fn begin_frame(&mut self) -> &mut FrameArena {
        self.current_slot = (self.current_slot + 1) % self.arenas.len();
        let arena = &mut self.arenas[self.current_slot];
        arena.reset();
        arena
    }

    #[must_use]
    pub fn current(&self) -> &FrameArena {
        &self.arenas[self.current_slot]
    }
}

/// Fixed-capacity pool allocator preventing steady-state heap allocations for fixed-size objects (`MEM-002`).
#[derive(Clone, Debug)]
pub struct FixedPool<T> {
    tag: SubsystemTag,
    slots: Vec<ArenaSlot<T>>,
    free_indices: BinaryHeap<Reverse<u32>>,
    len: usize,
}

impl<T> FixedPool<T> {
    #[must_use]
    pub fn with_capacity(tag: SubsystemTag, capacity: usize) -> Self {
        let mut slots = Vec::with_capacity(capacity);
        let mut free_indices = BinaryHeap::with_capacity(capacity);
        for idx in 0..capacity {
            slots.push(ArenaSlot {
                generation: 1,
                value: None,
            });
            free_indices.push(Reverse(idx as u32));
        }
        Self {
            tag,
            slots,
            free_indices,
            len: 0,
        }
    }

    #[must_use]
    pub const fn tag(&self) -> SubsystemTag {
        self.tag
    }

    #[must_use]
    pub fn capacity(&self) -> usize {
        self.slots.len()
    }

    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Acquires a pooled slot without growing capacity; returns `None` if the pool is exhausted.
    pub fn acquire(&mut self, value: T) -> Option<Handle<T>> {
        let Reverse(index) = self.free_indices.pop()?;
        let slot = &mut self.slots[index as usize];
        slot.value = Some(value);
        self.len += 1;
        Some(Handle::from_raw(GenerationId {
            index,
            generation: slot.generation,
        }))
    }

    pub fn release(&mut self, handle: Handle<T>) -> Option<T> {
        let id = handle.id();
        let slot = self.slots.get_mut(id.index as usize)?;
        if slot.generation != id.generation || slot.value.is_none() {
            return None;
        }
        let val = slot.value.take();
        slot.generation = slot.generation.wrapping_add(1).max(1);
        self.len -= 1;
        self.free_indices.push(Reverse(id.index));
        val
    }

    #[must_use]
    pub fn get(&self, handle: Handle<T>) -> Option<&T> {
        let id = handle.id();
        let slot = self.slots.get(id.index as usize)?;
        if slot.generation == id.generation {
            slot.value.as_ref()
        } else {
            None
        }
    }

    #[must_use]
    pub fn get_mut(&mut self, handle: Handle<T>) -> Option<&mut T> {
        let id = handle.id();
        let slot = self.slots.get_mut(id.index as usize)?;
        if slot.generation == id.generation {
            slot.value.as_mut()
        } else {
            None
        }
    }
}

// ============================================================================
// Right-Handed Y-Up 3D Math (`MATH-001`, `MATH-002`, `REN-005`)
// ============================================================================

/// 2D floating-point vector (`UV` coordinates, screen space, 2D sprites).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Vec2 {
    pub x: f32,
    pub y: f32,
}

impl Vec2 {
    pub const ZERO: Self = Self::new(0.0, 0.0);
    pub const ONE: Self = Self::new(1.0, 1.0);

    #[must_use]
    pub const fn new(x: f32, y: f32) -> Self {
        Self { x, y }
    }

    #[must_use]
    pub const fn splat(v: f32) -> Self {
        Self { x: v, y: v }
    }

    #[must_use]
    pub fn dot(self, rhs: Self) -> f32 {
        self.x * rhs.x + self.y * rhs.y
    }

    #[must_use]
    pub fn length_sq(self) -> f32 {
        self.dot(self)
    }

    #[must_use]
    pub fn length(self) -> f32 {
        self.length_sq().sqrt()
    }

    #[must_use]
    pub fn normalize_or_zero(self) -> Self {
        let len = self.length();
        if len > 1e-6 {
            self / len
        } else {
            Self::ZERO
        }
    }

    #[must_use]
    pub fn lerp(self, rhs: Self, t: f32) -> Self {
        self + (rhs - self) * t
    }
}

impl Add for Vec2 {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        Self::new(self.x + rhs.x, self.y + rhs.y)
    }
}

impl Sub for Vec2 {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        Self::new(self.x - rhs.x, self.y - rhs.y)
    }
}

impl Mul<f32> for Vec2 {
    type Output = Self;
    fn mul(self, rhs: f32) -> Self {
        Self::new(self.x * rhs, self.y * rhs)
    }
}

impl Div<f32> for Vec2 {
    type Output = Self;
    fn div(self, rhs: f32) -> Self {
        Self::new(self.x / rhs, self.y / rhs)
    }
}

impl AddAssign for Vec2 {
    fn add_assign(&mut self, rhs: Self) {
        self.x += rhs.x;
        self.y += rhs.y;
    }
}

impl SubAssign for Vec2 {
    fn sub_assign(&mut self, rhs: Self) {
        self.x -= rhs.x;
        self.y -= rhs.y;
    }
}

impl MulAssign<f32> for Vec2 {
    fn mul_assign(&mut self, rhs: f32) {
        self.x *= rhs;
        self.y *= rhs;
    }
}

impl Neg for Vec2 {
    type Output = Self;
    fn neg(self) -> Self {
        Self::new(-self.x, -self.y)
    }
}

/// 3D vector in right-handed Y-up space (`+X` right, `+Y` up, `-Z` forward).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Vec3 {
    pub x: f32,
    pub y: f32,
    pub z: f32,
}

impl Vec3 {
    pub const ZERO: Self = Self::new(0.0, 0.0, 0.0);
    pub const ONE: Self = Self::new(1.0, 1.0, 1.0);
    pub const X: Self = Self::new(1.0, 0.0, 0.0);
    pub const Y: Self = Self::new(0.0, 1.0, 0.0);
    pub const Z: Self = Self::new(0.0, 0.0, 1.0);
    pub const NEG_X: Self = Self::new(-1.0, 0.0, 0.0);
    pub const NEG_Y: Self = Self::new(0.0, -1.0, 0.0);
    pub const NEG_Z: Self = Self::new(0.0, 0.0, -1.0);

    #[must_use]
    pub const fn new(x: f32, y: f32, z: f32) -> Self {
        Self { x, y, z }
    }

    #[must_use]
    pub fn abs(self) -> Self {
        Self::new(self.x.abs(), self.y.abs(), self.z.abs())
    }

    #[must_use]
    pub const fn splat(v: f32) -> Self {
        Self::new(v, v, v)
    }

    #[must_use]
    pub fn scale(self, s: f32) -> Self {
        self * s
    }

    #[must_use]
    pub fn dot(self, rhs: Self) -> f32 {
        self.x * rhs.x + self.y * rhs.y + self.z * rhs.z
    }

    #[must_use]
    pub fn cross(self, rhs: Self) -> Self {
        Self::new(
            self.y * rhs.z - self.z * rhs.y,
            self.z * rhs.x - self.x * rhs.z,
            self.x * rhs.y - self.y * rhs.x,
        )
    }

    #[must_use]
    pub fn component_mul(self, rhs: Self) -> Self {
        Self::new(self.x * rhs.x, self.y * rhs.y, self.z * rhs.z)
    }

    #[must_use]
    pub fn min(self, rhs: Self) -> Self {
        Self::new(self.x.min(rhs.x), self.y.min(rhs.y), self.z.min(rhs.z))
    }

    #[must_use]
    pub fn max(self, rhs: Self) -> Self {
        Self::new(self.x.max(rhs.x), self.y.max(rhs.y), self.z.max(rhs.z))
    }

    #[must_use]
    pub fn length_sq(self) -> f32 {
        self.dot(self)
    }

    #[must_use]
    pub fn length(self) -> f32 {
        self.length_sq().sqrt()
    }

    #[must_use]
    pub fn distance(self, other: Self) -> f32 {
        (self - other).length()
    }

    #[must_use]
    pub fn normalize_or_zero(self) -> Self {
        let len = self.length();
        if len > 1e-6 {
            self / len
        } else {
            Self::ZERO
        }
    }

    #[must_use]
    pub fn lerp(self, rhs: Self, t: f32) -> Self {
        self + (rhs - self) * t
    }
}

impl Add for Vec3 {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        Self::new(self.x + rhs.x, self.y + rhs.y, self.z + rhs.z)
    }
}

impl AddAssign for Vec3 {
    fn add_assign(&mut self, rhs: Self) {
        *self = *self + rhs;
    }
}

impl Sub for Vec3 {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        Self::new(self.x - rhs.x, self.y - rhs.y, self.z - rhs.z)
    }
}

impl SubAssign for Vec3 {
    fn sub_assign(&mut self, rhs: Self) {
        *self = *self - rhs;
    }
}

impl Mul<f32> for Vec3 {
    type Output = Self;
    fn mul(self, rhs: f32) -> Self {
        Self::new(self.x * rhs, self.y * rhs, self.z * rhs)
    }
}

impl MulAssign<f32> for Vec3 {
    fn mul_assign(&mut self, rhs: f32) {
        *self = *self * rhs;
    }
}

impl Div<f32> for Vec3 {
    type Output = Self;
    fn div(self, rhs: f32) -> Self {
        Self::new(self.x / rhs, self.y / rhs, self.z / rhs)
    }
}

impl Neg for Vec3 {
    type Output = Self;
    fn neg(self) -> Self {
        Self::new(-self.x, -self.y, -self.z)
    }
}

/// 4D homogeneous vector (`#[repr(C)]`, 16-byte GPU buffer compatible).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Vec4 {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub w: f32,
}

impl Vec4 {
    pub const ZERO: Self = Self::new(0.0, 0.0, 0.0, 0.0);

    #[must_use]
    pub const fn new(x: f32, y: f32, z: f32, w: f32) -> Self {
        Self { x, y, z, w }
    }

    #[must_use]
    pub const fn from_vec3(v: Vec3, w: f32) -> Self {
        Self::new(v.x, v.y, v.z, w)
    }

    #[must_use]
    pub fn dot(self, rhs: Self) -> f32 {
        self.x * rhs.x + self.y * rhs.y + self.z * rhs.z + self.w * rhs.w
    }
}

/// Unit quaternion representing 3D orientation (`x, y, z` vector part, `w` scalar part).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Quat {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub w: f32,
}

impl Default for Quat {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl Quat {
    pub const IDENTITY: Self = Self::new(0.0, 0.0, 0.0, 1.0);

    #[must_use]
    pub const fn new(x: f32, y: f32, z: f32, w: f32) -> Self {
        Self { x, y, z, w }
    }

    #[must_use]
    pub fn from_axis_angle(axis: Vec3, angle_rad: f32) -> Self {
        let norm_axis = axis.normalize_or_zero();
        if norm_axis == Vec3::ZERO {
            return Self::IDENTITY;
        }
        let half = angle_rad * 0.5;
        let s = half.sin();
        Self::new(
            norm_axis.x * s,
            norm_axis.y * s,
            norm_axis.z * s,
            half.cos(),
        )
        .normalize()
    }

    #[must_use]
    pub fn from_rotation_y(angle_rad: f32) -> Self {
        let half = angle_rad * 0.5;
        Self::new(0.0, half.sin(), 0.0, half.cos())
    }

    #[must_use]
    pub fn dot(self, rhs: Self) -> f32 {
        self.x * rhs.x + self.y * rhs.y + self.z * rhs.z + self.w * rhs.w
    }

    #[must_use]
    pub fn normalize(self) -> Self {
        let len = self.dot(self).sqrt();
        if len > 1e-6 {
            Self::new(self.x / len, self.y / len, self.z / len, self.w / len)
        } else {
            Self::IDENTITY
        }
    }

    #[must_use]
    pub const fn conjugate(self) -> Self {
        Self::new(-self.x, -self.y, -self.z, self.w)
    }

    /// Spherical linear interpolation along the shortest arc.
    #[must_use]
    pub fn slerp(self, mut end: Self, t: f32) -> Self {
        let clamped_t = t.clamp(0.0, 1.0);
        let mut cos_theta = self.dot(end);
        if cos_theta < 0.0 {
            end = Self::new(-end.x, -end.y, -end.z, -end.w);
            cos_theta = -cos_theta;
        }
        if cos_theta > 0.9995 {
            return Self::new(
                self.x + (end.x - self.x) * clamped_t,
                self.y + (end.y - self.y) * clamped_t,
                self.z + (end.z - self.z) * clamped_t,
                self.w + (end.w - self.w) * clamped_t,
            )
            .normalize();
        }
        let theta = cos_theta.clamp(-1.0, 1.0).acos();
        let sin_theta = theta.sin();
        let wa = ((1.0 - clamped_t) * theta).sin() / sin_theta;
        let wb = (clamped_t * theta).sin() / sin_theta;
        Self::new(
            self.x * wa + end.x * wb,
            self.y * wa + end.y * wb,
            self.z * wa + end.z * wb,
            self.w * wa + end.w * wb,
        )
        .normalize()
    }
}

impl Mul<Quat> for Quat {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self {
        Self::new(
            self.w * rhs.x + self.x * rhs.w + self.y * rhs.z - self.z * rhs.y,
            self.w * rhs.y - self.x * rhs.z + self.y * rhs.w + self.z * rhs.x,
            self.w * rhs.z + self.x * rhs.y - self.y * rhs.x + self.z * rhs.w,
            self.w * rhs.w - self.x * rhs.x - self.y * rhs.y - self.z * rhs.z,
        )
    }
}

impl Mul<Vec3> for Quat {
    type Output = Vec3;
    fn mul(self, v: Vec3) -> Vec3 {
        let u = Vec3::new(self.x, self.y, self.z);
        let t = u.cross(v) * 2.0;
        v + t * self.w + u.cross(t)
    }
}

/// Column-major 4x4 homogeneous matrix matching Slang / HLSL / SPIR-V column layout (`MATH-001`, `REN-005`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Mat4 {
    pub cols: [[f32; 4]; 4],
}

impl Default for Mat4 {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl Mat4 {
    pub const IDENTITY: Self = Self {
        cols: [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
    };

    #[must_use]
    pub fn from_scale_rotation_translation(scale: Vec3, rotation: Quat, translation: Vec3) -> Self {
        let q = rotation.normalize();
        let x2 = q.x + q.x;
        let y2 = q.y + q.y;
        let z2 = q.z + q.z;
        let xx = q.x * x2;
        let xy = q.x * y2;
        let xz = q.x * z2;
        let yy = q.y * y2;
        let yz = q.y * z2;
        let zz = q.z * z2;
        let wx = q.w * x2;
        let wy = q.w * y2;
        let wz = q.w * z2;

        Self {
            cols: [
                [
                    (1.0 - (yy + zz)) * scale.x,
                    (xy + wz) * scale.x,
                    (xz - wy) * scale.x,
                    0.0,
                ],
                [
                    (xy - wz) * scale.y,
                    (1.0 - (xx + zz)) * scale.y,
                    (yz + wx) * scale.y,
                    0.0,
                ],
                [
                    (xz + wy) * scale.z,
                    (yz - wx) * scale.z,
                    (1.0 - (xx + yy)) * scale.z,
                    0.0,
                ],
                [translation.x, translation.y, translation.z, 1.0],
            ],
        }
    }

    /// Right-handed view matrix looking from `eye` toward `target` with `up` (`MATH-002`).
    #[must_use]
    pub fn look_at_rh(eye: Vec3, target: Vec3, up: Vec3) -> Self {
        let f = (target - eye).normalize_or_zero();
        let s = f.cross(up).normalize_or_zero();
        let u = s.cross(f);

        Self {
            cols: [
                [s.x, u.x, -f.x, 0.0],
                [s.y, u.y, -f.y, 0.0],
                [s.z, u.z, -f.z, 0.0],
                [-s.dot(eye), -u.dot(eye), f.dot(eye), 1.0],
            ],
        }
    }

    /// Right-handed Reverse-Z perspective matrix with an infinite far plane (`REN-005`).
    ///
    /// Maps `z = -z_near` to NDC depth `1.0` and `z -> -infinity` to NDC depth `0.0`.
    #[must_use]
    pub fn perspective_infinite_reverse_z_rh(
        fov_y_radians: f32,
        aspect_ratio: f32,
        z_near: f32,
    ) -> Self {
        let f = 1.0 / (fov_y_radians * 0.5).tan();
        Self {
            cols: [
                [f / aspect_ratio.max(1e-4), 0.0, 0.0, 0.0],
                [0.0, f, 0.0, 0.0],
                [0.0, 0.0, 0.0, -1.0],
                [0.0, 0.0, z_near, 0.0],
            ],
        }
    }

    #[must_use]
    pub fn transform_point3(&self, p: Vec3) -> Vec3 {
        let c0 = self.cols[0];
        let c1 = self.cols[1];
        let c2 = self.cols[2];
        let c3 = self.cols[3];
        Vec3::new(
            c0[0] * p.x + c1[0] * p.y + c2[0] * p.z + c3[0],
            c0[1] * p.x + c1[1] * p.y + c2[1] * p.z + c3[1],
            c0[2] * p.x + c1[2] * p.y + c2[2] * p.z + c3[2],
        )
    }

    #[must_use]
    pub fn mul_vec4(&self, v: Vec4) -> Vec4 {
        let c0 = self.cols[0];
        let c1 = self.cols[1];
        let c2 = self.cols[2];
        let c3 = self.cols[3];
        Vec4::new(
            c0[0] * v.x + c1[0] * v.y + c2[0] * v.z + c3[0] * v.w,
            c0[1] * v.x + c1[1] * v.y + c2[1] * v.z + c3[1] * v.w,
            c0[2] * v.x + c1[2] * v.y + c2[2] * v.z + c3[2] * v.w,
            c0[3] * v.x + c1[3] * v.y + c2[3] * v.z + c3[3] * v.w,
        )
    }
}

impl Mul<Mat4> for Mat4 {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self {
        let mut out = [[0.0f32; 4]; 4];
        for (col_idx, rhs_col) in rhs.cols.iter().enumerate() {
            let v = self.mul_vec4(Vec4::new(rhs_col[0], rhs_col[1], rhs_col[2], rhs_col[3]));
            out[col_idx] = [v.x, v.y, v.z, v.w];
        }
        Self { cols: out }
    }
}

// ============================================================================
// Deterministic PRNG, FNV-1a State Hashing & Structured Logging (`GEN-011`, `GEN-012`)
// ============================================================================

/// Deterministic Xorshift32 PRNG for cross-platform reproducible procedural seeds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeterministicRng {
    state: u32,
}

impl DeterministicRng {
    #[must_use]
    pub const fn new(seed: u32) -> Self {
        Self {
            state: if seed == 0 { 0x6D2B_79F5 } else { seed },
        }
    }

    pub fn next_u32(&mut self) -> u32 {
        let mut x = self.state;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.state = x;
        x
    }

    /// Returns a deterministic float in `[0.0, 1.0)`.
    pub fn next_f32_unit(&mut self) -> f32 {
        (self.next_u32() & 0x00FF_FFFF) as f32 / 16_777_216.0
    }

    /// Returns a deterministic float in `[-1.0, 1.0)`.
    pub fn next_f32_signed(&mut self) -> f32 {
        self.next_f32_unit() * 2.0 - 1.0
    }
}

/// 64-bit FNV-1a deterministic state digest hasher for replay verification.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fnv64Hasher {
    state: u64,
}

impl Default for Fnv64Hasher {
    fn default() -> Self {
        Self::new()
    }
}

impl Fnv64Hasher {
    pub const OFFSET_BASIS: u64 = 0xCBF2_9CE4_8422_2325;
    pub const PRIME: u64 = 0x0000_0100_0000_01B3;

    #[must_use]
    pub const fn new() -> Self {
        Self {
            state: Self::OFFSET_BASIS,
        }
    }

    pub fn write_bytes(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.state ^= u64::from(b);
            self.state = self.state.wrapping_mul(Self::PRIME);
        }
    }

    pub fn write_str(&mut self, s: &str) {
        self.write_u64(s.len() as u64);
        self.write_bytes(s.as_bytes());
    }

    pub fn write_u32(&mut self, v: u32) {
        self.write_bytes(&v.to_le_bytes());
    }

    pub fn write_u64(&mut self, v: u64) {
        self.write_bytes(&v.to_le_bytes());
    }

    pub fn write_i32(&mut self, v: i32) {
        self.write_bytes(&v.to_le_bytes());
    }

    /// Quantizes `f32` to `1/1024` fixed-point integer units before hashing, canonicalizing `NaN` and `-0.0`.
    pub fn write_quantized_f32(&mut self, v: f32) {
        if v.is_nan() {
            self.write_i32(i32::MIN);
        } else {
            let q = (v * 1024.0).round() as i32;
            self.write_i32(q);
        }
    }

    pub fn write_vec3(&mut self, v: Vec3) {
        self.write_quantized_f32(v.x);
        self.write_quantized_f32(v.y);
        self.write_quantized_f32(v.z);
    }

    pub fn write_quat(&mut self, q: Quat) {
        // Canonicalize quaternion hemisphere (`q` and `-q` represent the same 3D rotation).
        let sign = if q.w < 0.0 { -1.0 } else { 1.0 };
        self.write_quantized_f32(q.x * sign);
        self.write_quantized_f32(q.y * sign);
        self.write_quantized_f32(q.z * sign);
        self.write_quantized_f32(q.w * sign);
    }

    #[must_use]
    pub const fn finish(&self) -> u64 {
        self.state
    }
}

/// Structured log severity level (`GEN-011`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum LogLevel {
    Trace,
    Debug,
    Info,
    Warn,
    Error,
}

/// Structured diagnostic entry carrying subsystem tag, level, and actionable context (`GEN-010`, `GEN-011`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LogEntry {
    pub level: LogLevel,
    pub subsystem: SubsystemTag,
    pub message: String,
}

/// Ring-buffered structured logger filtering levels below `min_level` (`GEN-011`).
#[derive(Clone, Debug)]
pub struct StructuredLogger {
    pub min_level: LogLevel,
    max_entries: usize,
    entries: Vec<LogEntry>,
}

impl Default for StructuredLogger {
    fn default() -> Self {
        Self::new(LogLevel::Info, 256)
    }
}

impl StructuredLogger {
    #[must_use]
    pub fn new(min_level: LogLevel, max_entries: usize) -> Self {
        Self {
            min_level,
            max_entries: max_entries.max(1),
            entries: Vec::with_capacity(max_entries.min(64)),
        }
    }

    pub fn log(&mut self, level: LogLevel, subsystem: SubsystemTag, message: impl Into<String>) {
        if level < self.min_level {
            return;
        }
        if self.entries.len() >= self.max_entries {
            self.entries.remove(0);
        }
        self.entries.push(LogEntry {
            level,
            subsystem,
            message: message.into(),
        });
    }

    #[must_use]
    pub fn entries(&self) -> &[LogEntry] {
        &self.entries
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::FRAC_PI_2;

    #[test]
    fn arena_recycles_lowest_index_deterministically_with_incremented_generation() {
        let mut arena = Arena::new();
        let a = arena.insert("alpha");
        let b = arena.insert("beta");
        let c = arena.insert("gamma");
        assert_eq!((a.index, a.generation), (0, 1));
        assert_eq!((b.index, b.generation), (1, 1));
        assert_eq!((c.index, c.generation), (2, 1));

        // Remove out-of-order: index 2 then index 0; next insert must reuse index 0 first.
        assert_eq!(arena.remove(c), Some("gamma"));
        assert_eq!(arena.remove(a), Some("alpha"));
        assert_eq!(arena.get(a), None);

        let d = arena.insert("delta");
        assert_eq!((d.index, d.generation), (0, 2));
        assert_eq!(arena.get(d), Some(&"delta"));
    }

    #[test]
    fn typed_handle_roundtrips_through_tagged_raw_handle() {
        struct MeshMarker;
        const MESH_TAG: u32 = 0x4D45_5348;

        let handle: Handle<MeshMarker> = Handle::from_raw(GenerationId {
            index: 42,
            generation: 7,
        });
        let raw = handle.into_tagged_raw(MESH_TAG);
        assert_eq!(raw.validate_into::<MeshMarker>(MESH_TAG), Ok(handle));
        assert_eq!(
            raw.validate_into::<MeshMarker>(0xDEAD_BEEF),
            Err(HandleError::TypeTagMismatch {
                expected: 0xDEAD_BEEF,
                actual: MESH_TAG
            })
        );
    }

    #[test]
    fn frame_arena_allocates_aligned_slices_without_growing_heap() {
        let mut arena = FrameArena::with_capacity(SubsystemTag::Render, 1024);
        let initial_cap = arena.capacity_bytes();

        let a = arena.alloc_aligned(13, 16).unwrap();
        assert_eq!(a.len(), 13);
        let b = arena.alloc_aligned(64, 32).unwrap();
        assert_eq!(b.len(), 64);
        assert_eq!(arena.used_bytes(), 96);

        arena.reset();
        assert_eq!(arena.used_bytes(), 0);
        assert_eq!(arena.high_water_bytes(), 96);
        assert_eq!(arena.capacity_bytes(), initial_cap);
    }

    #[test]
    fn reverse_z_infinite_projection_maps_near_to_one_and_far_toward_zero() {
        let proj = Mat4::perspective_infinite_reverse_z_rh(FRAC_PI_2, 16.0 / 9.0, 0.1);

        let near_clip = proj.mul_vec4(Vec4::new(0.0, 0.0, -0.1, 1.0));
        let near_ndc_z = near_clip.z / near_clip.w;
        assert!((near_ndc_z - 1.0).abs() < 1e-5);

        let far_clip = proj.mul_vec4(Vec4::new(0.0, 0.0, -10_000.0, 1.0));
        let far_ndc_z = far_clip.z / far_clip.w;
        assert!(far_ndc_z > 0.0 && far_ndc_z < 1e-4);
    }

    #[test]
    fn quat_rotates_right_handed_vectors_and_slerps_smoothly() {
        let rot_y_90 = Quat::from_rotation_y(FRAC_PI_2);
        let rotated = rot_y_90 * Vec3::NEG_Z;
        // Rotating -Z by +90 deg around +Y in right-handed coordinates yields -X.
        assert!((rotated.x + 1.0).abs() < 1e-5);
        assert!(rotated.z.abs() < 1e-5);

        let mid = Quat::IDENTITY.slerp(rot_y_90, 0.5);
        let diag = mid * Vec3::NEG_Z;
        assert!((diag.x + std::f32::consts::FRAC_1_SQRT_2).abs() < 1e-4);
    }

    #[test]
    fn fnv64_and_rng_are_bit_exact() {
        let mut rng_a = DeterministicRng::new(0x4D4F_4E4F);
        let mut rng_b = DeterministicRng::new(0x4D4F_4E4F);
        let mut hash_a = Fnv64Hasher::new();
        let mut hash_b = Fnv64Hasher::new();

        for _ in 0..32 {
            hash_a.write_quantized_f32(rng_a.next_f32_unit());
            hash_b.write_quantized_f32(rng_b.next_f32_unit());
        }
        assert_eq!(hash_a.finish(), hash_b.finish());
    }

    #[test]
    fn job_pool_and_task_graph_execute_deterministically_and_catch_cycles() {
        let pool = JobPool::new(4);
        let inputs: Vec<u32> = (0..64).collect();
        let squares = pool.parallel_map_deterministic(&inputs, 8, |_idx, &v| v * v);
        assert_eq!(squares.len(), 64);
        assert_eq!(squares[9], 81);
        assert_eq!(squares[63], 63 * 63);

        let mut dag = TaskGraph::new();
        let t_input = dag.add_task("PollInput");
        let t_phys = dag.add_task("StepPhysics");
        let t_audio = dag.add_task("UpdateAudio");
        let t_render = dag.add_task("ExtractRender");
        dag.add_dependency(t_phys, t_input).unwrap();
        dag.add_dependency(t_audio, t_input).unwrap();
        dag.add_dependency(t_render, t_phys).unwrap();
        dag.add_dependency(t_render, t_audio).unwrap();

        let waves = dag.compile_waves().unwrap();
        assert_eq!(
            waves,
            vec![vec![t_input], vec![t_phys, t_audio], vec![t_render]]
        );

        dag.add_dependency(t_input, t_render).unwrap();
        assert!(matches!(
            dag.compile_waves(),
            Err(TaskGraphError::CycleDetected { .. })
        ));
    }

    #[test]
    fn world_pos64_preserves_millimetre_precision_at_million_metre_distances() {
        let camera = WorldPos64::from_f64(2_000_000.0, 0.0, -5_000_000.0);
        let mut player = camera;
        player.translate(Vec3::new(1.25, 0.5, -0.75));
        let rel = player.relative_to(camera);
        assert!((rel.x - 1.25).abs() < 1e-5);
        assert!((rel.z + 0.75).abs() < 1e-5);
        assert!((det_sin(FRAC_PI_2) - 1.0).abs() < 1e-5);
        assert!(det_cos(FRAC_PI_2).abs() < 1e-5);

        // Verify integer-only Q16.16 `Fix32` & `FixVec2` bit-exact RTS lockstep math (`DET-002`).
        let fv = FixVec2::new(Fix32::from_int(3), Fix32::from_int(4));
        assert_eq!(fv.length(), Fix32::from_int(5));
        let norm = fv.normalize_or_zero();
        assert!((norm.x.to_f32() - 0.6).abs() < 1e-3);
        assert!((norm.y.to_f32() - 0.8).abs() < 1e-3);
    }

    #[test]
    fn profiler_summarizes_frame_metrics_and_exports_chrome_trace() {
        let mut prof = Profiler::new(true, 16);
        prof.begin_frame();
        prof.record_span("PhysicsStep", SubsystemTag::Physics, 0, 1_000, 450_000);
        prof.end_frame(2_000_000);
        let summary = prof.summary();
        assert_eq!(summary.frame_count, 1);
        assert!((summary.avg_frame_ms - 2.0).abs() < 1e-3);
        assert!(prof.export_chrome_trace_json().contains("PhysicsStep"));
        prof.record_gpu_pass("VisibilityBufferRaster", 500_000, 310_000);
        assert!(prof.export_tracy_csv().contains("VisibilityBufferRaster"));

        // Verify per-subsystem MemoryBudgetTracker (`MEM-004`).
        let mut mem = MemoryBudgetTracker::new();
        mem.record_alloc(SubsystemTag::Render, 64 * 1024);
        mem.record_alloc(SubsystemTag::Render, 32 * 1024);
        mem.record_free(SubsystemTag::Render, 64 * 1024);
        let st = mem.stats(SubsystemTag::Render);
        assert_eq!(st.current_bytes, 32 * 1024);
        assert_eq!(st.high_water_bytes, 96 * 1024);

        // Verify read-shared vs write-exclusive component wave synthesis (`JOB-002`).
        let mut rw_dag = TaskGraph::new();
        let r1 = rw_dag.add_task_with_access("ReadTransformsA", &[ComponentAccess::read(1)]);
        let r2 = rw_dag.add_task_with_access("ReadTransformsB", &[ComponentAccess::read(1)]);
        let w1 = rw_dag.add_task_with_access("WriteTransforms", &[ComponentAccess::write(1)]);
        let r3 = rw_dag.add_task_with_access("ReadTransformsAfter", &[ComponentAccess::read(1)]);
        let waves = rw_dag.compile_waves().unwrap();
        assert_eq!(waves, vec![vec![r1, r2], vec![w1], vec![r3]]);
    }
}
