//! Compatibility facade re-exporting Vulkan 1.3 texture atlas (`vk_atlas`), compute PSO
//! compilation (`vk_pso_cache`), ray-tracing BLAS (`vk_blas`), GPU UI/MSDF pass (`vk_ui_pass`),
//! unified persistent upload / ring-buffer staging allocator (`PersistentUploadBuf`, `VkStagingRing`),
//! and small RAII handle cleanup guards for partial-init error paths (`GPU-011`, `REN-H05`, `REN-H06`).

use std::ptr::{copy_nonoverlapping, null};

use monorok_rhi::RhiError;

use crate::vk_hal::imp::{VkBuffer, VkDeviceMemory, VkImage, VulkanHardwareRuntime};

pub use crate::vk_atlas::{build_default_pbr_atlas_rgba8, PbrAtlasPacker};
#[allow(unused_imports)]
pub(crate) use crate::vk_atlas::{
    create_sparse_rgba8_2d_array, pack_mipmapped_array_layer_stage,
    pack_mipmapped_atlas_tile_stage, resample_rgba8_rect, resample_rgba8_to_tile,
    update_mipmapped_rgba8_atlas_tile, update_rgba8_2d_image_in_place,
    upload_bindless_2d_images_batch, upload_bindless_2d_images_batch_async,
    upload_mipmapped_rgba8_sampled_atlas, upload_rgba8_sampled_atlas,
    upload_sparse_tiled_rgba8_atlas,
};
#[allow(unused_imports)]
pub(crate) use crate::vk_blas::{
    build_persistent_blas_ex, prepare_unbuilt_persistent_blas_ex, upload_mesh_staging_async,
    PersistentBlasEntry, UnbuiltBlasBuildDesc,
};
#[allow(unused_imports)]
pub(crate) use crate::vk_pso_cache::{compile_cached_pso, CachedComputePso};
#[allow(unused_imports)]
pub(crate) use crate::vk_ui_pass::execute_gpu_ui_msdf_pass_impl;

/// Default total size of the persistent Vulkan upload staging ring (`32 MiB`, split across
/// `FRAMES_IN_FLIGHT` slots -> `16 MiB` per in-flight transfer slot).
pub(crate) const DEFAULT_STAGING_RING_BYTES: usize = 32 * 1024 * 1024;

/// Unified persistently mapped `HOST_VISIBLE | HOST_COHERENT` Vulkan upload buffer (`GPU-005`).
///
/// Mapped once at creation so streaming and per-frame uploads perform a direct `memcpy` without
/// per-upload `vkAllocateMemory`, `vkCreateBuffer`, or `vkMapMemory` syscalls.
#[allow(dead_code)]
pub(crate) struct PersistentUploadBuf {
    pub(crate) buf: VkBuffer,
    pub(crate) mem: VkDeviceMemory,
    pub(crate) mapped_addr: usize,
    pub(crate) dev_addr: u64,
    pub(crate) cap_bytes: usize,
}

#[allow(dead_code)]
impl PersistentUploadBuf {
    pub(crate) fn new(
        hw: &VulkanHardwareRuntime,
        cap_bytes: usize,
        usage: u32,
        bda_rt: Option<&crate::vk_rt::RtExtensionFns>,
    ) -> Result<Self, RhiError> {
        let safe_cap = cap_bytes.max(64);
        let (buf, mem, mapped_addr, dev_addr) =
            hw.create_persistent_mapped_buffer(safe_cap as u64, usage, bda_rt)?;
        Ok(Self {
            buf,
            mem,
            mapped_addr,
            dev_addr,
            cap_bytes: safe_cap,
        })
    }

    pub(crate) fn write_bytes(&self, src: &[u8]) {
        self.write_at(0, src);
    }

    pub(crate) fn write_at(&self, byte_offset: usize, src: &[u8]) {
        if self.mapped_addr == 0 || src.is_empty() || byte_offset >= self.cap_bytes {
            return;
        }
        let len = src.len().min(self.cap_bytes - byte_offset);
        if len > 0 {
            // SAFETY: `mapped_addr + byte_offset .. + len` lies inside the persistently mapped
            // `HOST_COHERENT` region of `self.cap_bytes` synchronized via timeline semaphores.
            unsafe {
                copy_nonoverlapping(
                    src.as_ptr(),
                    (self.mapped_addr + byte_offset) as *mut u8,
                    len,
                );
            }
        }
    }

    pub(crate) fn read_u32_words(&self, word_count: usize) -> Vec<u32> {
        let max_words = self.cap_bytes / 4;
        let count = word_count.min(max_words);
        if count == 0 || self.mapped_addr == 0 {
            return Vec::new();
        }
        let mut out = vec![0u32; count];
        // SAFETY: `mapped_addr` points to a `HOST_COHERENT` region of `self.cap_bytes` and
        // `count * 4 <= self.cap_bytes`.
        unsafe {
            copy_nonoverlapping(
                self.mapped_addr as *const u8,
                out.as_mut_ptr().cast::<u8>(),
                count * 4,
            );
        }
        out
    }

    pub(crate) fn destroy(&mut self, hw: &VulkanHardwareRuntime) {
        // SAFETY: Caller guarantees GPU work referencing this buffer has completed.
        unsafe {
            if self.mapped_addr != 0 && self.mem != 0 {
                (hw.dev_fns.unmap_memory)(hw.device, self.mem);
            }
            if self.buf != 0 {
                (hw.dev_fns.destroy_buffer)(hw.device, self.buf, null());
            }
            if self.mem != 0 {
                (hw.dev_fns.free_memory)(hw.device, self.mem, null());
            }
        }
        self.buf = 0;
        self.mem = 0;
        self.mapped_addr = 0;
        self.dev_addr = 0;
        self.cap_bytes = 0;
    }
}

/// Pure sub-allocation result produced by [`StagingRingAllocator`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct StagingSubAlloc {
    pub(crate) slot_idx: usize,
    pub(crate) global_offset: u64,
    pub(crate) size: usize,
}

/// Lock-free-layout ring-buffer sub-allocator dividing a single persistent staging buffer into
/// `slot_count` (`FRAMES_IN_FLIGHT`) timeline-fenced slices with power-of-two sub-allocation alignment.
#[derive(Clone, Debug)]
pub(crate) struct StagingRingAllocator {
    slot_cap: usize,
    slot_count: usize,
    active_slot: usize,
    slot_cursors: Vec<usize>,
    slot_timelines: Vec<u64>,
}

#[allow(dead_code)]
impl StagingRingAllocator {
    pub(crate) fn new(total_bytes: usize, slot_count: usize) -> Self {
        let slots = slot_count.max(1);
        let raw_cap = total_bytes / slots;
        // Align each slot's base offset to 256 bytes so all Vulkan buffer/image copies stay aligned.
        let slot_cap = (raw_cap & !255).max(256);
        Self {
            slot_cap,
            slot_count: slots,
            active_slot: 0,
            slot_cursors: vec![0; slots],
            slot_timelines: vec![0; slots],
        }
    }

    #[must_use]
    pub(crate) const fn slot_capacity(&self) -> usize {
        self.slot_cap
    }

    #[must_use]
    pub(crate) const fn slot_count(&self) -> usize {
        self.slot_count
    }

    #[must_use]
    pub(crate) const fn total_capacity(&self) -> usize {
        self.slot_cap * self.slot_count
    }

    #[must_use]
    pub(crate) const fn active_slot(&self) -> usize {
        self.active_slot
    }

    #[must_use]
    pub(crate) fn used_in_active_slot(&self) -> usize {
        self.slot_cursors[self.active_slot]
    }

    #[must_use]
    pub(crate) fn pending_timeline(&self, slot_idx: usize) -> u64 {
        self.slot_timelines.get(slot_idx).copied().unwrap_or(0)
    }

    /// Sub-allocates `size` bytes aligned to `align` (clamped to power-of-two `>= 16`) from the
    /// active slot. Returns `None` if the active slot lacks room (caller should advance/recycle).
    pub(crate) fn allocate(&mut self, size: usize, align: usize) -> Option<StagingSubAlloc> {
        let eff_align = align.max(16).next_power_of_two();
        let mask = eff_align - 1;
        let cur = self.slot_cursors[self.active_slot];
        let aligned_local = cur.checked_add(mask)? & !mask;
        let end = aligned_local.checked_add(size)?;
        if end > self.slot_cap {
            return None;
        }
        self.slot_cursors[self.active_slot] = end;
        let global_offset = (self.active_slot * self.slot_cap + aligned_local) as u64;
        Some(StagingSubAlloc {
            slot_idx: self.active_slot,
            global_offset,
            size,
        })
    }

    /// Advances to the next ring slot (wrapping around modulo `slot_count`), resets its bump
    /// cursor to `0`, and returns `(new_slot_idx, timeline_value_to_wait_on)`.
    pub(crate) fn advance_slot(&mut self) -> (usize, u64) {
        self.active_slot = (self.active_slot + 1) % self.slot_count;
        let wait_tl = self.slot_timelines[self.active_slot];
        self.slot_cursors[self.active_slot] = 0;
        (self.active_slot, wait_tl)
    }

    /// Records the GPU timeline semaphore value that must complete before `slot_idx` is recycled.
    pub(crate) fn mark_slot_submitted(&mut self, slot_idx: usize, timeline_val: u64) {
        if let Some(slot_tl) = self.slot_timelines.get_mut(slot_idx) {
            *slot_tl = (*slot_tl).max(timeline_val);
        }
    }
}

/// A staged byte range inside [`VkStagingRing`] ready for `vkCmdCopyBuffer` / `vkCmdCopyBufferToImage`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct VkStagingSlice {
    pub(crate) buffer: VkBuffer,
    pub(crate) offset: u64,
    #[allow(dead_code)]
    pub(crate) size: u64,
    pub(crate) slot_idx: usize,
}

/// Persistent `HOST_COHERENT` ring-buffer staging allocator (`32 MiB` across `FRAMES_IN_FLIGHT`)
/// backed by a single [`PersistentUploadBuf`] to eliminate per-upload host allocations and
/// `vkQueueWaitIdle` stalls during streaming texture & mesh transfers.
pub(crate) struct VkStagingRing {
    upload: PersistentUploadBuf,
    allocator: StagingRingAllocator,
}

impl VkStagingRing {
    pub(crate) fn new_default(hw: &VulkanHardwareRuntime) -> Result<Self, RhiError> {
        Self::new(hw, DEFAULT_STAGING_RING_BYTES, crate::FRAMES_IN_FLIGHT)
    }

    pub(crate) fn new(
        hw: &VulkanHardwareRuntime,
        total_bytes: usize,
        slot_count: usize,
    ) -> Result<Self, RhiError> {
        let allocator = StagingRingAllocator::new(total_bytes, slot_count);
        let upload = PersistentUploadBuf::new(
            hw,
            allocator.total_capacity(),
            crate::vk_rt::VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            None,
        )?;
        Ok(Self { upload, allocator })
    }

    #[allow(dead_code)]
    #[must_use]
    pub(crate) const fn slot_capacity(&self) -> usize {
        self.allocator.slot_capacity()
    }

    /// Sub-allocates an aligned slice inside the persistent staging ring and copies `data` into
    /// mapped `HOST_COHERENT` memory.
    ///
    /// If the current frame slot is full, automatically wraps to the next ring slot and waits ONLY
    /// on that slot's transfer timeline semaphore value (`0` `vkQueueWaitIdle` stalls!).
    /// Returns `Ok(None)` if `data.len()` exceeds a single slot's capacity so callers can fall back
    /// to a dedicated staging allocation for oversized payloads.
    pub(crate) fn stage_bytes(
        &mut self,
        hw: &VulkanHardwareRuntime,
        data: &[u8],
        align: usize,
    ) -> Result<Option<VkStagingSlice>, RhiError> {
        if data.len() > self.allocator.slot_capacity() {
            return Ok(None);
        }
        let sub = if let Some(s) = self.allocator.allocate(data.len(), align) {
            s
        } else {
            let (_next_slot, wait_tl) = self.allocator.advance_slot();
            hw.wait_transfer_timeline(wait_tl)?;
            let Some(s) = self.allocator.allocate(data.len(), align) else {
                return Ok(None);
            };
            s
        };
        if !data.is_empty() {
            self.upload.write_at(sub.global_offset as usize, data);
        }
        Ok(Some(VkStagingSlice {
            buffer: self.upload.buf,
            offset: sub.global_offset,
            size: data.len() as u64,
            slot_idx: sub.slot_idx,
        }))
    }

    pub(crate) fn mark_submitted(&mut self, slot_idx: usize, timeline_val: u64) {
        self.allocator.mark_slot_submitted(slot_idx, timeline_val);
    }

    pub(crate) fn destroy(&mut self, hw: &VulkanHardwareRuntime) {
        self.upload.destroy(hw);
    }
}

/// RAII cleanup guard for a partially initialized `VkBuffer` handle.
#[allow(dead_code)]
pub(crate) struct VkBufferGuard<'a> {
    hw: &'a VulkanHardwareRuntime,
    handle: VkBuffer,
}

#[allow(dead_code)]
impl<'a> VkBufferGuard<'a> {
    pub(crate) const fn new(hw: &'a VulkanHardwareRuntime, handle: VkBuffer) -> Self {
        Self { hw, handle }
    }

    pub(crate) const fn handle(&self) -> VkBuffer {
        self.handle
    }

    pub(crate) fn disarm(mut self) -> VkBuffer {
        let h = self.handle;
        self.handle = 0;
        h
    }
}

impl Drop for VkBufferGuard<'_> {
    fn drop(&mut self) {
        if self.handle != 0 {
            // SAFETY: Guard owns this `VkBuffer` on early-error unwind; no GPU work references it.
            unsafe {
                (self.hw.dev_fns.destroy_buffer)(self.hw.device, self.handle, null());
            }
            self.handle = 0;
        }
    }
}

/// RAII cleanup guard for a partially initialized `VkImage` handle.
#[allow(dead_code)]
pub(crate) struct VkImageGuard<'a> {
    hw: &'a VulkanHardwareRuntime,
    handle: VkImage,
}

#[allow(dead_code)]
impl<'a> VkImageGuard<'a> {
    pub(crate) const fn new(hw: &'a VulkanHardwareRuntime, handle: VkImage) -> Self {
        Self { hw, handle }
    }

    pub(crate) const fn handle(&self) -> VkImage {
        self.handle
    }

    pub(crate) fn disarm(mut self) -> VkImage {
        let h = self.handle;
        self.handle = 0;
        h
    }
}

impl Drop for VkImageGuard<'_> {
    fn drop(&mut self) {
        if self.handle != 0 {
            // SAFETY: Guard owns this `VkImage` on early-error unwind; no GPU work references it.
            unsafe {
                (self.hw.dev_fns.destroy_image)(self.hw.device, self.handle, null());
            }
            self.handle = 0;
        }
    }
}

/// RAII cleanup guard for a partially initialized `VkDeviceMemory` allocation.
#[allow(dead_code)]
pub(crate) struct VkMemoryGuard<'a> {
    hw: &'a VulkanHardwareRuntime,
    handle: VkDeviceMemory,
}

#[allow(dead_code)]
impl<'a> VkMemoryGuard<'a> {
    pub(crate) const fn new(hw: &'a VulkanHardwareRuntime, handle: VkDeviceMemory) -> Self {
        Self { hw, handle }
    }

    pub(crate) const fn handle(&self) -> VkDeviceMemory {
        self.handle
    }

    pub(crate) fn disarm(mut self) -> VkDeviceMemory {
        let h = self.handle;
        self.handle = 0;
        h
    }
}

impl Drop for VkMemoryGuard<'_> {
    fn drop(&mut self) {
        if self.handle != 0 {
            // SAFETY: Guard owns this `VkDeviceMemory` on early-error unwind; unbound or destroyed first.
            unsafe {
                (self.hw.dev_fns.free_memory)(self.hw.device, self.handle, null());
            }
            self.handle = 0;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn staging_ring_suballocation_alignment_and_wraparound() {
        // 4 KiB total across 2 frames-in-flight -> 2 KiB per slot (256-byte aligned).
        let mut ring = StagingRingAllocator::new(4096, 2);
        assert_eq!(ring.slot_count(), 2);
        assert_eq!(ring.slot_capacity(), 2048);
        assert_eq!(ring.total_capacity(), 4096);
        assert_eq!(ring.active_slot(), 0);

        // First sub-allocation starts at global offset 0.
        let a0 = ring.allocate(300, 16).expect("a0");
        assert_eq!(
            a0,
            StagingSubAlloc {
                slot_idx: 0,
                global_offset: 0,
                size: 300,
            }
        );

        // Second allocation requests 256-byte alignment -> rounds 300 up to 512.
        let a1 = ring.allocate(500, 256).expect("a1");
        assert_eq!(
            a1,
            StagingSubAlloc {
                slot_idx: 0,
                global_offset: 512,
                size: 500,
            }
        );
        assert_eq!(a1.global_offset % 256, 0);

        // Non-power-of-two alignment rounds up to next power-of-two (48 -> 64):
        // cursor = 1012 -> aligned to 64 = 1024.
        let a2 = ring.allocate(900, 48).expect("a2");
        assert_eq!(a2.global_offset, 1024);
        assert_eq!(ring.used_in_active_slot(), 1924);

        // Mark slot 0 submitted at timeline value 7.
        ring.mark_slot_submitted(0, 7);
        assert_eq!(ring.pending_timeline(0), 7);

        // Next 256-byte allocation overflows slot 0 (1924 + 256 > 2048) -> returns None.
        assert!(ring.allocate(256, 16).is_none());

        // Advance to slot 1: untouched slot returns wait timeline 0, starts at offset 2048.
        let (slot1, wait1) = ring.advance_slot();
        assert_eq!(slot1, 1);
        assert_eq!(wait1, 0);
        let b0 = ring.allocate(1536, 256).expect("b0");
        assert_eq!(b0.slot_idx, 1);
        assert_eq!(b0.global_offset, 2048);
        ring.mark_slot_submitted(1, 11);

        // Advance wraps around back to slot 0, returning wait timeline 7 and resetting cursor to 0.
        let (slot0_wrap, wait0) = ring.advance_slot();
        assert_eq!(slot0_wrap, 0);
        assert_eq!(wait0, 7);
        assert_eq!(ring.used_in_active_slot(), 0);
        let c0 = ring.allocate(2048, 256).expect("exact full slot fit");
        assert_eq!(c0.slot_idx, 0);
        assert_eq!(c0.global_offset, 0);
        ring.mark_slot_submitted(0, 15);

        // Oversized allocation (> slot_capacity) always fails cleanly for one-shot fallback.
        let (slot1_wrap, wait1_again) = ring.advance_slot();
        assert_eq!(slot1_wrap, 1);
        assert_eq!(wait1_again, 11);
        assert!(ring.allocate(2049, 16).is_none());
    }

    #[test]
    fn staging_ring_default_32mib_layout_and_multi_cycle_wraparound() {
        let mut ring = StagingRingAllocator::new(DEFAULT_STAGING_RING_BYTES, 2);
        assert_eq!(ring.slot_capacity(), 16 * 1024 * 1024);
        assert_eq!(ring.total_capacity(), 32 * 1024 * 1024);

        let mut expected_wait = [0u64; 2];
        for cycle in 1..=10u64 {
            let cur = ring.active_slot();
            let sub = ring.allocate(12 * 1024 * 1024, 256).expect("12 MiB chunk");
            assert_eq!(sub.slot_idx, cur);
            assert_eq!(sub.global_offset, (cur * 16 * 1024 * 1024) as u64);
            // Second 12 MiB chunk doesn't fit in 16 MiB slot -> must wrap.
            assert!(ring.allocate(12 * 1024 * 1024, 256).is_none());
            ring.mark_slot_submitted(cur, cycle);
            expected_wait[cur] = cycle;

            let (next_slot, wait_tl) = ring.advance_slot();
            assert_eq!(next_slot, (cur + 1) % 2);
            assert_eq!(wait_tl, expected_wait[next_slot]);
        }
    }
}
