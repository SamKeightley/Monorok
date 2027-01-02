//! GPU memory heap sub-allocation and OS VRAM pressure tracking (`SPEC.md GPU-005`).

/// Sub-allocated region within a large [`GpuHeapSubAllocator`] (`GPU-005`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuSubAllocation {
    pub offset_bytes: u64,
    pub aligned_size_bytes: u64,
}

/// 64 KB-aligned free-list GPU heap sub-allocator tracking residency & VRAM budget (`GPU-005`).
#[derive(Clone, Debug)]
pub struct GpuHeapSubAllocator {
    capacity_bytes: u64,
    vram_budget_bytes: u64,
    alignment_bytes: u64,
    free_spans: Vec<(u64, u64)>,
    used_bytes: u64,
    high_water_bytes: u64,
}

impl GpuHeapSubAllocator {
    /// Default DirectX 12 / Vulkan placed-resource alignment (`64 KiB`).
    pub const DEFAULT_ALIGNMENT_64K: u64 = 64 * 1024;

    #[must_use]
    pub fn new(capacity_bytes: u64, vram_budget_bytes: u64) -> Self {
        Self::with_alignment(
            capacity_bytes,
            vram_budget_bytes,
            Self::DEFAULT_ALIGNMENT_64K,
        )
    }

    /// Creates a free-list GPU heap sub-allocator with custom minimum power-of-two alignment
    /// (e.g., `256` bytes for Vulkan buffers or `4096` bytes for pooled image slabs).
    #[must_use]
    pub fn with_alignment(
        capacity_bytes: u64,
        vram_budget_bytes: u64,
        alignment_bytes: u64,
    ) -> Self {
        let align = alignment_bytes.max(16).next_power_of_two();
        let cap = capacity_bytes.max(align);
        Self {
            capacity_bytes: cap,
            vram_budget_bytes: vram_budget_bytes.max(cap),
            alignment_bytes: align,
            free_spans: vec![(0, cap)],
            used_bytes: 0,
            high_water_bytes: 0,
        }
    }

    #[must_use]
    pub const fn used_bytes(&self) -> u64 {
        self.used_bytes
    }

    #[must_use]
    pub const fn high_water_bytes(&self) -> u64 {
        self.high_water_bytes
    }

    #[must_use]
    pub const fn vram_budget_bytes(&self) -> u64 {
        self.vram_budget_bytes
    }

    /// Updates the OS-reported available VRAM budget (e.g., from `IDXGIAdapter3::QueryVideoMemoryInfo`).
    pub fn notify_os_vram_budget(&mut self, new_budget_bytes: u64) {
        self.vram_budget_bytes = new_budget_bytes;
    }

    #[must_use]
    pub const fn is_over_vram_budget(&self) -> bool {
        self.used_bytes > self.vram_budget_bytes
    }

    /// Sub-allocates a block aligned to `self.alignment_bytes` using first-fit free-list splitting (`GPU-005`).
    pub fn allocate(&mut self, size_bytes: u64) -> Option<GpuSubAllocation> {
        self.allocate_aligned(size_bytes, self.alignment_bytes)
    }

    /// Sub-allocates a block whose start offset is a multiple of `max(alignment_bytes, self.alignment_bytes)`
    /// using first-fit free-list splitting (`GPU-005`).
    pub fn allocate_aligned(
        &mut self,
        size_bytes: u64,
        alignment_bytes: u64,
    ) -> Option<GpuSubAllocation> {
        if size_bytes == 0 {
            return None;
        }
        let align = alignment_bytes
            .max(self.alignment_bytes)
            .next_power_of_two();
        let aligned_size = size_bytes.div_ceil(self.alignment_bytes) * self.alignment_bytes;
        let align_mask = align - 1;
        let (idx, aligned_start, pad) =
            self.free_spans
                .iter()
                .enumerate()
                .find_map(|(i, &(start, span_len))| {
                    let a_start = start.checked_add(align_mask)? & !align_mask;
                    let p = a_start - start;
                    let needed = p.checked_add(aligned_size)?;
                    (span_len >= needed).then_some((i, a_start, p))
                })?;
        let (start, span_len) = self.free_spans[idx];
        let tail_start = aligned_start + aligned_size;
        let tail_len = (start + span_len) - tail_start;
        match (pad > 0, tail_len > 0) {
            (false, false) => {
                self.free_spans.remove(idx);
            }
            (true, false) => {
                self.free_spans[idx] = (start, pad);
            }
            (false, true) => {
                self.free_spans[idx] = (tail_start, tail_len);
            }
            (true, true) => {
                self.free_spans[idx] = (start, pad);
                self.free_spans.insert(idx + 1, (tail_start, tail_len));
            }
        }
        self.used_bytes += aligned_size;
        self.high_water_bytes = self.high_water_bytes.max(self.used_bytes);
        Some(GpuSubAllocation {
            offset_bytes: aligned_start,
            aligned_size_bytes: aligned_size,
        })
    }

    /// Frees a previously sub-allocated block and coalesces adjacent free spans (`GPU-005`).
    pub fn free(&mut self, alloc: GpuSubAllocation) {
        if alloc.aligned_size_bytes == 0 {
            return;
        }
        self.used_bytes = self.used_bytes.saturating_sub(alloc.aligned_size_bytes);
        self.free_spans
            .push((alloc.offset_bytes, alloc.aligned_size_bytes));
        self.free_spans.sort_by_key(|&(off, _)| off);

        let mut merged: Vec<(u64, u64)> = Vec::with_capacity(self.free_spans.len());
        for (off, len) in self.free_spans.drain(..) {
            if let Some(last) = merged.last_mut() {
                if last.0 + last.1 == off {
                    last.1 += len;
                    continue;
                }
            }
            merged.push((off, len));
        }
        self.free_spans = merged;
    }

    #[must_use]
    pub const fn capacity_bytes(&self) -> u64 {
        self.capacity_bytes
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn heap_suballocator_supports_custom_alignment_and_coalesces_on_free() {
        let mut slab = GpuHeapSubAllocator::with_alignment(64 * 1024, 64 * 1024, 256);
        let a = slab.allocate_aligned(300, 256).expect("alloc a");
        assert_eq!(a.offset_bytes, 0);
        assert_eq!(a.aligned_size_bytes, 512);
        let b = slab.allocate_aligned(1024, 4096).expect("alloc b");
        assert_eq!(b.offset_bytes, 4096);
        assert_eq!(b.aligned_size_bytes, 1024);
        // Leading gap [512..4096) can still satisfy a small 256B-aligned allocation!
        let c = slab.allocate_aligned(512, 256).expect("alloc c");
        assert_eq!(c.offset_bytes, 512);
        slab.free(a);
        slab.free(b);
        slab.free(c);
        assert_eq!(slab.used_bytes(), 0);
        let full = slab
            .allocate_aligned(64 * 1024, 256)
            .expect("coalesced full");
        assert_eq!(full.offset_bytes, 0);
    }
}
