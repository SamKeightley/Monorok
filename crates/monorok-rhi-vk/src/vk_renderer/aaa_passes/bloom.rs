use std::ffi::c_void;
use std::mem::size_of;
use std::ptr::{addr_of, addr_of_mut, null};

use monorok_rhi::RhiError;

use crate::vk_common::{compile_cached_pso, CachedComputePso};
use crate::vk_hal::imp::{
    VkBuffer, VkCommandBuffer, VkDescriptorBufferInfo, VkDescriptorPool,
    VkDescriptorPoolCreateInfo, VkDescriptorPoolSize, VkDescriptorSet, VkDescriptorSetAllocateInfo,
    VkDeviceMemory, VkMemoryBarrier, VulkanHardwareRuntime, STYPE_DESCRIPTOR_POOL_CREATE_INFO,
    STYPE_DESCRIPTOR_SET_ALLOCATE_INFO, STYPE_MEMORY_BARRIER, VK_ACCESS_SHADER_READ_BIT,
    VK_ACCESS_SHADER_WRITE_BIT, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
    VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_PIPELINE_BIND_POINT_COMPUTE,
    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
};

use super::super::types::{alloc_persistent_upload, sbo_binding, sbo_write, PersistentUploadBuf};

const BLOOM_MIPS: usize = 5;
const BLOOM_STEP_COUNT: usize = 9; // 5 downsamples (mip 0..4) + 4 upsamples (mip 3..0)

#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct GpuBloomPassUniforms {
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
    mip_level: u32,
    atrous_active: u32,
    threshold: f32,
    filter_radius: f32,
}
const _: () = assert!(size_of::<GpuBloomPassUniforms>() == 32);

type BloomMipBuf = (VkBuffer, VkDeviceMemory, u64, u32, u32);

pub(in crate::vk_renderer) struct DualKawaseBloomState {
    down_pso: CachedComputePso,
    up_pso: CachedComputePso,
    desc_pool: VkDescriptorPool,
    // `[slot_idx][step_idx 0..9]`
    desc_sets: [[VkDescriptorSet; BLOOM_STEP_COUNT]; 2],
    uni_up: [[PersistentUploadBuf; BLOOM_STEP_COUNT]; 2],
    mip_bufs: [BloomMipBuf; BLOOM_MIPS],
    width: u32,
    height: u32,
}

impl DualKawaseBloomState {
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub(in crate::vk_renderer) fn create(
        hw: &VulkanHardwareRuntime,
        down_spirv: &[u8],
        up_spirv: &[u8],
        width: u32,
        height: u32,
        gbuffer_buf: VkBuffer,
        gbuffer_size: u64,
        atrous_buf: VkBuffer,
        atrous_size: u64,
    ) -> Result<Self, RhiError> {
        let bindings = [
            sbo_binding(0),
            sbo_binding(1),
            sbo_binding(2),
            sbo_binding(3),
            sbo_binding(4),
        ];
        let down_pso = compile_cached_pso(hw, down_spirv, "csBloomDownsampleKaris", &bindings)?;
        let up_pso = compile_cached_pso(hw, up_spirv, "csBloomUpsampleDualKawase", &bindings)?;

        let mip_bufs = Self::alloc_mips(hw, width, height)?;

        let mut uni_slot0 = Vec::with_capacity(BLOOM_STEP_COUNT);
        let mut uni_slot1 = Vec::with_capacity(BLOOM_STEP_COUNT);
        for _ in 0..BLOOM_STEP_COUNT {
            uni_slot0.push(alloc_persistent_upload(
                hw,
                size_of::<GpuBloomPassUniforms>(),
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                None,
            )?);
            uni_slot1.push(alloc_persistent_upload(
                hw,
                size_of::<GpuBloomPassUniforms>(),
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                None,
            )?);
        }
        let uni_up: [[PersistentUploadBuf; BLOOM_STEP_COUNT]; 2] = [
            uni_slot0
                .try_into()
                .map_err(|_| RhiError::BackendInitFailed)?,
            uni_slot1
                .try_into()
                .map_err(|_| RhiError::BackendInitFailed)?,
        ];

        let mut desc_pool: VkDescriptorPool = 0;
        let mut flat_sets = [0u64; BLOOM_STEP_COUNT * 2];
        // SAFETY: Allocates 18 persistent descriptor sets (`2 slots × 9 steps`).
        unsafe {
            let pool_sz = VkDescriptorPoolSize {
                ty: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                descriptor_count: (BLOOM_STEP_COUNT * 2 * 5) as u32,
            };
            let dp_ci = VkDescriptorPoolCreateInfo {
                s_type: STYPE_DESCRIPTOR_POOL_CREATE_INFO,
                p_next: null(),
                flags: 0,
                max_sets: (BLOOM_STEP_COUNT * 2) as u32,
                pool_size_count: 1,
                p_pool_sizes: addr_of!(pool_sz),
            };
            let _ = (hw.dev_fns.create_descriptor_pool)(
                hw.device,
                addr_of!(dp_ci),
                null(),
                addr_of_mut!(desc_pool),
            );
            let dsls = [down_pso.dsl; BLOOM_STEP_COUNT * 2];
            let ai = VkDescriptorSetAllocateInfo {
                s_type: STYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
                p_next: null(),
                descriptor_pool: desc_pool,
                descriptor_set_count: (BLOOM_STEP_COUNT * 2) as u32,
                p_set_layouts: dsls.as_ptr(),
            };
            let _ = (hw.dev_fns.allocate_descriptor_sets)(
                hw.device,
                addr_of!(ai),
                flat_sets.as_mut_ptr(),
            );
        }
        let mut desc_sets = [[0u64; BLOOM_STEP_COUNT]; 2];
        desc_sets[0].copy_from_slice(&flat_sets[..BLOOM_STEP_COUNT]);
        desc_sets[1].copy_from_slice(&flat_sets[BLOOM_STEP_COUNT..(BLOOM_STEP_COUNT * 2)]);

        let inst = Self {
            down_pso,
            up_pso,
            desc_pool,
            desc_sets,
            uni_up,
            mip_bufs,
            width,
            height,
        };
        inst.rebind_sets(hw, gbuffer_buf, gbuffer_size, atrous_buf, atrous_size);
        Ok(inst)
    }

    fn alloc_mips(
        hw: &VulkanHardwareRuntime,
        width: u32,
        height: u32,
    ) -> Result<[BloomMipBuf; BLOOM_MIPS], RhiError> {
        let mut out = Vec::with_capacity(BLOOM_MIPS);
        let mut mw = width.div_ceil(2).max(1);
        let mut mh = height.div_ceil(2).max(1);
        for _ in 0..BLOOM_MIPS {
            let bytes = (u64::from(mw) * u64::from(mh) * 16).max(64);
            let (b, m) = hw.create_device_local_buffer(
                bytes,
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                None,
                true,
            )?;
            out.push((b, m, bytes, mw, mh));
            mw = mw.div_ceil(2).max(1);
            mh = mh.div_ceil(2).max(1);
        }
        out.try_into().map_err(|_| RhiError::BackendInitFailed)
    }

    pub(in crate::vk_renderer) const fn mip0_buffer(&self) -> (VkBuffer, u64) {
        (self.mip_bufs[0].0, self.mip_bufs[0].2)
    }

    #[allow(clippy::too_many_arguments)]
    pub(in crate::vk_renderer) fn resize_and_rebind(
        &mut self,
        hw: &VulkanHardwareRuntime,
        width: u32,
        height: u32,
        gbuffer_buf: VkBuffer,
        gbuffer_size: u64,
        atrous_buf: VkBuffer,
        atrous_size: u64,
    ) -> Result<(), RhiError> {
        // SAFETY: Caller already called `device_wait_idle` during `resize_attachments`.
        unsafe {
            for (b, m, _, _, _) in &mut self.mip_bufs {
                if *b != 0 {
                    (hw.dev_fns.destroy_buffer)(hw.device, *b, null());
                    *b = 0;
                }
                if *m != 0 {
                    (hw.dev_fns.free_memory)(hw.device, *m, null());
                    *m = 0;
                }
            }
        }
        self.mip_bufs = Self::alloc_mips(hw, width, height)?;
        self.width = width;
        self.height = height;
        self.rebind_sets(hw, gbuffer_buf, gbuffer_size, atrous_buf, atrous_size);
        Ok(())
    }

    fn rebind_sets(
        &self,
        hw: &VulkanHardwareRuntime,
        gbuffer_buf: VkBuffer,
        gbuffer_size: u64,
        atrous_buf: VkBuffer,
        atrous_size: u64,
    ) {
        for slot in 0..2 {
            // Downsample steps 0..5: step 0 reads gbuffer/atrous -> mip0; step m writes mip[m] from mip[m-1].
            for step in 0..BLOOM_STEP_COUNT {
                let (src_b, src_sz, dst_b, dst_sz) = if step == 0 {
                    (
                        self.mip_bufs[0].0,
                        self.mip_bufs[0].2,
                        self.mip_bufs[0].0,
                        self.mip_bufs[0].2,
                    )
                } else if step < BLOOM_MIPS {
                    (
                        self.mip_bufs[step - 1].0,
                        self.mip_bufs[step - 1].2,
                        self.mip_bufs[step].0,
                        self.mip_bufs[step].2,
                    )
                } else {
                    // Upsample steps 5..8: mip4->mip3, mip3->mip2, mip2->mip1, mip1->mip0.
                    let up_i = step - BLOOM_MIPS;
                    let src_m = (BLOOM_MIPS - 1) - up_i;
                    let dst_m = src_m - 1;
                    (
                        self.mip_bufs[src_m].0,
                        self.mip_bufs[src_m].2,
                        self.mip_bufs[dst_m].0,
                        self.mip_bufs[dst_m].2,
                    )
                };
                let b0 = VkDescriptorBufferInfo {
                    buffer: self.uni_up[slot][step].buf,
                    offset: 0,
                    range: size_of::<GpuBloomPassUniforms>() as u64,
                };
                let b1 = VkDescriptorBufferInfo {
                    buffer: src_b,
                    offset: 0,
                    range: src_sz,
                };
                let b2 = VkDescriptorBufferInfo {
                    buffer: dst_b,
                    offset: 0,
                    range: dst_sz,
                };
                let b3 = VkDescriptorBufferInfo {
                    buffer: gbuffer_buf,
                    offset: 0,
                    range: gbuffer_size.max(48),
                };
                let b4 = VkDescriptorBufferInfo {
                    buffer: atrous_buf,
                    offset: 0,
                    range: atrous_size.max(16),
                };
                let set = self.desc_sets[slot][step];
                let writes = [
                    sbo_write(set, 0, addr_of!(b0)),
                    sbo_write(set, 1, addr_of!(b1)),
                    sbo_write(set, 2, addr_of!(b2)),
                    sbo_write(set, 3, addr_of!(b3)),
                    sbo_write(set, 4, addr_of!(b4)),
                ];
                // SAFETY: All `VkDescriptorBufferInfo` descriptors live through `update_descriptor_sets`.
                unsafe {
                    (hw.dev_fns.update_descriptor_sets)(
                        hw.device,
                        writes.len() as u32,
                        writes.as_ptr(),
                        0,
                        null(),
                    );
                }
            }
        }
    }

    #[allow(clippy::too_many_lines)]
    pub(in crate::vk_renderer) unsafe fn record_dispatches(
        &self,
        hw: &VulkanHardwareRuntime,
        cmd_buf: VkCommandBuffer,
        slot_idx: usize,
        render_w: u32,
        render_h: u32,
        atrous_active: bool,
    ) {
        let mut dims = [(1u32, 1u32); BLOOM_MIPS];
        let mut mw = render_w.div_ceil(2).max(1);
        let mut mh = render_h.div_ceil(2).max(1);
        for d in &mut dims {
            *d = (
                mw.min(self.width.div_ceil(2).max(1)),
                mh.min(self.height.div_ceil(2).max(1)),
            );
            mw = mw.div_ceil(2).max(1);
            mh = mh.div_ceil(2).max(1);
        }

        let rw_bar = VkMemoryBarrier {
            s_type: STYPE_MEMORY_BARRIER,
            p_next: null(),
            src_access_mask: VK_ACCESS_SHADER_WRITE_BIT,
            dst_access_mask: VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
        };

        // SAFETY: Records 5 Karis downsample dispatches + 4 Dual-Kawase tent upsample dispatches.
        unsafe {
            (hw.dev_fns.cmd_bind_pipeline)(
                cmd_buf,
                VK_PIPELINE_BIND_POINT_COMPUTE,
                self.down_pso.pipeline,
            );
            for m in 0..BLOOM_MIPS {
                let (sw, sh) = if m == 0 {
                    (render_w, render_h)
                } else {
                    dims[m - 1]
                };
                let (dw, dh) = dims[m];
                let bu = GpuBloomPassUniforms {
                    src_w: sw,
                    src_h: sh,
                    dst_w: dw,
                    dst_h: dh,
                    mip_level: m as u32,
                    atrous_active: u32::from(atrous_active),
                    threshold: 1.0,
                    filter_radius: 1.0,
                };
                self.uni_up[slot_idx][m].write_bytes(std::slice::from_raw_parts(
                    addr_of!(bu).cast::<u8>(),
                    size_of::<GpuBloomPassUniforms>(),
                ));
                let set = self.desc_sets[slot_idx][m];
                (hw.dev_fns.cmd_bind_descriptor_sets)(
                    cmd_buf,
                    VK_PIPELINE_BIND_POINT_COMPUTE,
                    self.down_pso.pipe_layout,
                    0,
                    1,
                    addr_of!(set),
                    0,
                    null(),
                );
                (hw.dev_fns.cmd_dispatch)(cmd_buf, dw.div_ceil(8), dh.div_ceil(8), 1);
                (hw.dev_fns.cmd_pipeline_barrier)(
                    cmd_buf,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    0,
                    1,
                    addr_of!(rw_bar).cast::<c_void>(),
                    0,
                    null(),
                    0,
                    null(),
                );
            }

            (hw.dev_fns.cmd_bind_pipeline)(
                cmd_buf,
                VK_PIPELINE_BIND_POINT_COMPUTE,
                self.up_pso.pipeline,
            );
            for up_i in 0..(BLOOM_MIPS - 1) {
                let step = BLOOM_MIPS + up_i;
                let src_m = (BLOOM_MIPS - 1) - up_i;
                let dst_m = src_m - 1;
                let (sw, sh) = dims[src_m];
                let (dw, dh) = dims[dst_m];
                let bu = GpuBloomPassUniforms {
                    src_w: sw,
                    src_h: sh,
                    dst_w: dw,
                    dst_h: dh,
                    mip_level: dst_m as u32,
                    atrous_active: u32::from(atrous_active),
                    threshold: 1.0,
                    filter_radius: 1.15,
                };
                self.uni_up[slot_idx][step].write_bytes(std::slice::from_raw_parts(
                    addr_of!(bu).cast::<u8>(),
                    size_of::<GpuBloomPassUniforms>(),
                ));
                let set = self.desc_sets[slot_idx][step];
                (hw.dev_fns.cmd_bind_descriptor_sets)(
                    cmd_buf,
                    VK_PIPELINE_BIND_POINT_COMPUTE,
                    self.up_pso.pipe_layout,
                    0,
                    1,
                    addr_of!(set),
                    0,
                    null(),
                );
                (hw.dev_fns.cmd_dispatch)(cmd_buf, dw.div_ceil(8), dh.div_ceil(8), 1);
                (hw.dev_fns.cmd_pipeline_barrier)(
                    cmd_buf,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    0,
                    1,
                    addr_of!(rw_bar).cast::<c_void>(),
                    0,
                    null(),
                    0,
                    null(),
                );
            }
        }
    }

    pub(in crate::vk_renderer) unsafe fn destroy(&mut self, hw: &VulkanHardwareRuntime) {
        // SAFETY: Caller has waited for GPU idle; releases owned PSOs, pool, and buffers once.
        unsafe {
            if self.desc_pool != 0 {
                (hw.dev_fns.destroy_descriptor_pool)(hw.device, self.desc_pool, null());
                self.desc_pool = 0;
            }
            for pso in [&self.down_pso, &self.up_pso] {
                (hw.dev_fns.destroy_pipeline)(hw.device, pso.pipeline, null());
                (hw.dev_fns.destroy_pipeline_layout)(hw.device, pso.pipe_layout, null());
                (hw.dev_fns.destroy_descriptor_set_layout)(hw.device, pso.dsl, null());
                (hw.dev_fns.destroy_shader_module)(hw.device, pso.shader_mod, null());
            }
            for slot_arr in &self.uni_up {
                for up in slot_arr {
                    if up.mapped_addr != 0 && up.mem != 0 {
                        (hw.dev_fns.unmap_memory)(hw.device, up.mem);
                    }
                    if up.buf != 0 {
                        (hw.dev_fns.destroy_buffer)(hw.device, up.buf, null());
                    }
                    if up.mem != 0 {
                        (hw.dev_fns.free_memory)(hw.device, up.mem, null());
                    }
                }
            }
            for (b, m, _, _, _) in &self.mip_bufs {
                if *b != 0 {
                    (hw.dev_fns.destroy_buffer)(hw.device, *b, null());
                }
                if *m != 0 {
                    (hw.dev_fns.free_memory)(hw.device, *m, null());
                }
            }
        }
    }
}
