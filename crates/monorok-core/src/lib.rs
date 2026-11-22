#![forbid(unsafe_code)]
//! `monorok-core`: Zero-dependency deterministic primitives, generational arenas,
//! fixed-step simulation clocks, 3D math types, and 64-bit FNV-1a state hashing.

use std::fmt;

/// Fixed-timestep simulation clock (default 60 Hz = 16,666,667 ns).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FixedClock {
    pub tick: u64,
    pub dt_nanos: u64,
    accumulator_nanos: u64,
}

impl FixedClock {
    pub const HZ_60_NANOS: u64 = 16_666_667;

    pub const fn new(dt_nanos: u64) -> Self {
        Self {
            tick: 0,
            dt_nanos,
            accumulator_nanos: 0,
        }
    }

    pub fn dt_seconds(&self) -> f32 {
        (self.dt_nanos as f64 / 1_000_000_000.0) as f32
    }

    /// Feeds elapsed wall-clock nanoseconds and returns how many deterministic fixed ticks to run.
    pub fn accumulate(&mut self, frame_nanos: u64, max_steps: u32) -> u32 {
        self.accumulator_nanos = self.accumulator_nanos.saturating_add(frame_nanos);
        let mut steps = 0;
        while self.accumulator_nanos >= self.dt_nanos && steps < max_steps {
            self.accumulator_nanos -= self.dt_nanos;
            self.tick += 1;
            steps += 1;
        }
        steps
    }

    pub fn advance_single_tick(&mut self) {
        self.tick += 1;
    }
}

/// Generational handle preventing ABA use-after-free bugs without raw pointers.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct GenerationId {
    pub index: u32,
    pub generation: u32,
}

impl fmt::Debug for GenerationId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Id({}:g{})", self.index, self.generation)
    }
}

#[derive(Clone, Debug)]
struct ArenaSlot<T> {
    generation: u32,
    value: Option<T>,
}

/// Deterministic generational arena using sorted free-slot recycling.
#[derive(Clone, Debug)]
pub struct Arena<T> {
    slots: Vec<ArenaSlot<T>>,
    free_indices: Vec<u32>,
    len: usize,
}

impl<T> Default for Arena<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> Arena<T> {
    pub const fn new() -> Self {
        Self {
            slots: Vec::new(),
            free_indices: Vec::new(),
            len: 0,
        }
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn insert(&mut self, value: T) -> GenerationId {
        self.len += 1;
        if let Some(index) = self.free_indices.first().copied() {
            self.free_indices.remove(0);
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
        self.free_indices.push(id.index);
        self.free_indices.sort_unstable();
        removed
    }

    pub fn get(&self, id: GenerationId) -> Option<&T> {
        let slot = self.slots.get(id.index as usize)?;
        if slot.generation == id.generation {
            slot.value.as_ref()
        } else {
            None
        }
    }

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
}

/// 3D vector with deterministic fixed-point quantization helpers for hashing.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Vec3 {
    pub x: f32,
    pub y: f32,
    pub z: f32,
}

impl Vec3 {
    pub const ZERO: Self = Self::new(0.0, 0.0, 0.0);
    pub const ONE: Self = Self::new(1.0, 1.0, 1.0);

    pub const fn new(x: f32, y: f32, z: f32) -> Self {
        Self { x, y, z }
    }

    pub fn add(self, rhs: Self) -> Self {
        Self::new(self.x + rhs.x, self.y + rhs.y, self.z + rhs.z)
    }

    pub fn sub(self, rhs: Self) -> Self {
        Self::new(self.x - rhs.x, self.y - rhs.y, self.z - rhs.z)
    }

    pub fn scale(self, s: f32) -> Self {
        Self::new(self.x * s, self.y * s, self.z * s)
    }

    pub fn dot(self, rhs: Self) -> f32 {
        self.x * rhs.x + self.y * rhs.y + self.z * rhs.z
    }

    pub fn length_sq(self) -> f32 {
        self.dot(self)
    }

    pub fn length(self) -> f32 {
        self.length_sq().sqrt()
    }
}

/// Deterministic Xorshift32 PRNG for cross-platform reproducible procedural seeds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeterministicRng {
    state: u32,
}

impl DeterministicRng {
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

    pub fn next_f32_unit(&mut self) -> f32 {
        (self.next_u32() & 0x00FF_FFFF) as f32 / 16_777_216.0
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

    pub const fn new() -> Self {
        Self {
            state: Self::OFFSET_BASIS,
        }
    }

    pub fn write_bytes(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.state ^= b as u64;
            self.state = self.state.wrapping_mul(Self::PRIME);
        }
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

    /// Quantizes `f32` to 1/1024 fixed-point integer units before hashing.
    pub fn write_quantized_f32(&mut self, v: f32) {
        let q = (v * 1024.0).round() as i32;
        self.write_i32(q);
    }

    pub fn write_vec3(&mut self, v: Vec3) {
        self.write_quantized_f32(v.x);
        self.write_quantized_f32(v.y);
        self.write_quantized_f32(v.z);
    }

    pub const fn finish(&self) -> u64 {
        self.state
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arena_recycles_slots_with_incremented_generation() {
        let mut arena = Arena::new();
        let a = arena.insert("alpha");
        let b = arena.insert("beta");
        assert_eq!(a.index, 0);
        assert_eq!(a.generation, 1);
        assert_eq!(b.index, 1);

        assert_eq!(arena.remove(a), Some("alpha"));
        assert_eq!(arena.get(a), None);

        let c = arena.insert("gamma");
        assert_eq!(c.index, 0);
        assert_eq!(c.generation, 2);
        assert_eq!(arena.get(c), Some(&"gamma"));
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
}
