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
        let cap = capacity_bytes.max(Self::DEFAULT_ALIGNMENT_64K);
        Self {
            capacity_bytes: cap,
            vram_budget_bytes: vram_budget_bytes.max(cap),
            alignment_bytes: Self::DEFAULT_ALIGNMENT_64K,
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

    /// Sub-allocates a 64 KiB-aligned block using first-fit free-list splitting (`GPU-005`).
    pub fn allocate(&mut self, size_bytes: u64) -> Option<GpuSubAllocation> {
        if size_bytes == 0 {
            return None;
        }
        let aligned = size_bytes.div_ceil(self.alignment_bytes) * self.alignment_bytes;
        let idx = self
            .free_spans
            .iter()
            .position(|&(_, len)| len >= aligned)?;
        let (start, span_len) = self.free_spans[idx];
        if span_len == aligned {
            self.free_spans.remove(idx);
        } else {
            self.free_spans[idx] = (start + aligned, span_len - aligned);
        }
        self.used_bytes += aligned;
        self.high_water_bytes = self.high_water_bytes.max(self.used_bytes);
        Some(GpuSubAllocation {
            offset_bytes: start,
            aligned_size_bytes: aligned,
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
