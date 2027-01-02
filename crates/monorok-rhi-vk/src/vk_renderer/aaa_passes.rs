//! AAA Visual Upgrade GPU Pass Modules for [`super::VulkanRenderer`]:
//! - `RtFroxelFogState`: Hardware-ray-shadowed temporal `80×45×48` 3D Froxel Volumetric Fog
//!   feeding linear HDR pre-tonemap compositing in Pass 2B (`shaders/froxel_fog.slang`).
//! - `DualKawaseBloomState`: 5-Mip Physically Based Karis Downsample + Dual-Kawase Tent Upsample
//!   HDR Bloom Pyramid (`shaders/modules/svgf_post.slang`).
//! - `FoliageWindGpuState`: GPU Compute Foliage & Grass Wind Deformation (`csDeformFoliageWind`)
//!   with exact `currPos`/`prevPos` SVGF motion vectors and batched BLAS refit.

use std::collections::BTreeMap;
use std::ffi::c_void;
use std::mem::size_of;
use std::ptr::{addr_of, addr_of_mut, null};

use monorok_rhi::{
    GpuAnomalyGust, GpuFogVolume, GpuFoliageBindVertex, GpuFoliageWindJob, GpuFrameUniforms,
    RhiError, MAX_GPU_FOG_VOLUMES,
};

use crate::vk_common::{compile_cached_pso, CachedComputePso, PersistentBlasEntry};
use crate::vk_hal::imp::{
    VkBuffer, VkBufferCopy, VkCommandBuffer, VkDescriptorBufferInfo, VkDescriptorPool,
    VkDescriptorPoolCreateInfo, VkDescriptorPoolSize, VkDescriptorSet, VkDescriptorSetAllocateInfo,
    VkDescriptorSetLayoutBinding, VkDeviceMemory, VkMemoryBarrier, VkWriteDescriptorSet,
    VulkanHardwareRuntime, STYPE_DESCRIPTOR_POOL_CREATE_INFO, STYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
    STYPE_MEMORY_BARRIER, STYPE_WRITE_DESCRIPTOR_SET, VK_ACCESS_SHADER_READ_BIT,
    VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
    VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_PIPELINE_BIND_POINT_COMPUTE,
    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
    VK_SHADER_STAGE_COMPUTE_BIT,
};
use crate::vk_rt::{
    VkAccelerationStructureKHR, VkWriteDescriptorSetAsKHR, STYPE_WRITE_DESC_SET_AS_KHR,
    VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR,
};

use super::types::{
    alloc_persistent_upload, emit_batched_blas_refits, sbo_binding, sbo_write, PersistentUploadBuf,
    VK_ACCESS_AS_READ_BIT_KHR, VK_ACCESS_TRANSFER_READ_BIT, VK_PIPELINE_STAGE_AS_BUILD_BIT_KHR,
};

const RT_FROXEL_COUNT: u64 = 80 * 45 * 48;
const RT_FROXEL_BYTES: u64 = RT_FROXEL_COUNT * 16;
const BLOOM_MIPS: usize = 5;
const BLOOM_STEP_COUNT: usize = 9; // 5 downsamples (mip 0..4) + 4 upsamples (mip 3..0)
const MAX_FOLIAGE_WIND_JOBS: usize = 256;
const MAX_ANOMALY_GUSTS: usize = 16;

#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct GpuRtFroxelUniforms {
    prev_view_proj: [[f32; 4]; 4],
    cam_eye_fov: [f32; 4],
    cam_forward_aspect: [f32; 4],
    cam_right_near: [f32; 4],
    cam_up_far: [f32; 4],
    sun_dir_lux: [f32; 4],
    sun_color_base_sigma: [f32; 4],
    height_aniso_sky: [f32; 4],
    counts: [u32; 4],
}
const _: () = assert!(size_of::<GpuRtFroxelUniforms>() == 192);

/// Hardware-ray-shadowed temporal `80×45×48` 3D Froxel Volumetric Fog state attached to `VulkanRenderer`.
pub(super) struct RtFroxelFogState {
    inject_pso: CachedComputePso,
    march_pso: CachedComputePso,
    desc_pool: VkDescriptorPool,
    // `[slot_idx][parity]` so per-slot uploads/TLAS/lights never race frame N-1 while history ping-pongs.
    desc_sets: [[VkDescriptorSet; 2]; 2],
    uni_up: [PersistentUploadBuf; 2],
    vol_up: [PersistentUploadBuf; 2],
    hist_bufs: [(VkBuffer, VkDeviceMemory); 2],
    integ_buf: (VkBuffer, VkDeviceMemory),
    dummy_u32_buf: (VkBuffer, VkDeviceMemory),
    parity: usize,
    pub(super) fog_volumes: Vec<GpuFogVolume>,
}

impl RtFroxelFogState {
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub(super) fn create(
        hw: &VulkanHardwareRuntime,
        inject_rt_spirv: &[u8],
        march_spirv: &[u8],
        tlas_slots: [VkAccelerationStructureKHR; 2],
        lights_bufs: [VkBuffer; 2],
        lights_cap: u64,
    ) -> Result<Self, RhiError> {
        let rt_froxel_bindings = [
            sbo_binding(0),
            sbo_binding(1),
            sbo_binding(2),
            sbo_binding(3),
            sbo_binding(4),
            sbo_binding(5),
            sbo_binding(6),
            sbo_binding(7),
            VkDescriptorSetLayoutBinding {
                binding: 8,
                descriptor_type: VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR,
                descriptor_count: 1,
                stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
                p_immutable_samplers: null(),
            },
        ];
        let inject_pso = compile_cached_pso(
            hw,
            inject_rt_spirv,
            "csInjectAndTemporalFroxelFogRt",
            &rt_froxel_bindings,
        )?;
        let march_pso = compile_cached_pso(
            hw,
            march_spirv,
            "csMarchFroxelRayTransmittance",
            &rt_froxel_bindings,
        )?;

        let hist_a = hw.create_device_local_buffer(
            RT_FROXEL_BYTES,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            None,
            true,
        )?;
        let hist_b = hw.create_device_local_buffer(
            RT_FROXEL_BYTES,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            None,
            true,
        )?;
        let integ_buf = hw.create_device_local_buffer(
            RT_FROXEL_BYTES,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            None,
            true,
        )?;
        let dummy_u32_buf =
            hw.create_device_local_buffer(16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, None, true)?;
        let uni_up = [
            alloc_persistent_upload(
                hw,
                size_of::<GpuRtFroxelUniforms>(),
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                None,
            )?,
            alloc_persistent_upload(
                hw,
                size_of::<GpuRtFroxelUniforms>(),
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                None,
            )?,
        ];
        let vol_cap = MAX_GPU_FOG_VOLUMES * size_of::<GpuFogVolume>();
        let vol_up = [
            alloc_persistent_upload(hw, vol_cap, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, None)?,
            alloc_persistent_upload(hw, vol_cap, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, None)?,
        ];

        let mut desc_pool: VkDescriptorPool = 0;
        let mut flat_sets = [0u64; 4];
        // SAFETY: Allocates 4 persistent descriptor sets (`[slot][parity]`) and binds froxel buffers + per-slot TLAS.
        unsafe {
            let pool_sizes = [
                VkDescriptorPoolSize {
                    ty: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                    descriptor_count: 36,
                },
                VkDescriptorPoolSize {
                    ty: VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR,
                    descriptor_count: 4,
                },
            ];
            let dp_ci = VkDescriptorPoolCreateInfo {
                s_type: STYPE_DESCRIPTOR_POOL_CREATE_INFO,
                p_next: null(),
                flags: 0,
                max_sets: 4,
                pool_size_count: pool_sizes.len() as u32,
                p_pool_sizes: pool_sizes.as_ptr(),
            };
            let _ = (hw.dev_fns.create_descriptor_pool)(
                hw.device,
                addr_of!(dp_ci),
                null(),
                addr_of_mut!(desc_pool),
            );
            let dsls = [inject_pso.dsl; 4];
            let ai = VkDescriptorSetAllocateInfo {
                s_type: STYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
                p_next: null(),
                descriptor_pool: desc_pool,
                descriptor_set_count: 4,
                p_set_layouts: dsls.as_ptr(),
            };
            let _ = (hw.dev_fns.allocate_descriptor_sets)(
                hw.device,
                addr_of!(ai),
                flat_sets.as_mut_ptr(),
            );
            let hist_arr = [hist_a.0, hist_b.0];
            for slot in 0..2 {
                for parity in 0..2 {
                    let fset = flat_sets[slot * 2 + parity];
                    let as_ext = VkWriteDescriptorSetAsKHR {
                        s_type: STYPE_WRITE_DESC_SET_AS_KHR,
                        p_next: null(),
                        acceleration_structure_count: 1,
                        p_acceleration_structures: addr_of!(tlas_slots[slot]),
                    };
                    let b0 = VkDescriptorBufferInfo {
                        buffer: uni_up[slot].buf,
                        offset: 0,
                        range: uni_up[slot].cap_bytes as u64,
                    };
                    let b1 = VkDescriptorBufferInfo {
                        buffer: vol_up[slot].buf,
                        offset: 0,
                        range: vol_up[slot].cap_bytes as u64,
                    };
                    let b2 = VkDescriptorBufferInfo {
                        buffer: lights_bufs[slot],
                        offset: 0,
                        range: lights_cap.max(64),
                    };
                    let b3 = VkDescriptorBufferInfo {
                        buffer: hist_arr[parity],
                        offset: 0,
                        range: RT_FROXEL_BYTES,
                    };
                    let b4 = VkDescriptorBufferInfo {
                        buffer: hist_arr[1 - parity],
                        offset: 0,
                        range: RT_FROXEL_BYTES,
                    };
                    let b5 = VkDescriptorBufferInfo {
                        buffer: integ_buf.0,
                        offset: 0,
                        range: RT_FROXEL_BYTES,
                    };
                    let b6 = VkDescriptorBufferInfo {
                        buffer: dummy_u32_buf.0,
                        offset: 0,
                        range: 16,
                    };
                    let b7 = VkDescriptorBufferInfo {
                        buffer: dummy_u32_buf.0,
                        offset: 0,
                        range: 16,
                    };
                    let writes = [
                        sbo_write(fset, 0, addr_of!(b0)),
                        sbo_write(fset, 1, addr_of!(b1)),
                        sbo_write(fset, 2, addr_of!(b2)),
                        sbo_write(fset, 3, addr_of!(b3)),
                        sbo_write(fset, 4, addr_of!(b4)),
                        sbo_write(fset, 5, addr_of!(b5)),
                        sbo_write(fset, 6, addr_of!(b6)),
                        sbo_write(fset, 7, addr_of!(b7)),
                        VkWriteDescriptorSet {
                            s_type: STYPE_WRITE_DESCRIPTOR_SET,
                            p_next: addr_of!(as_ext).cast::<c_void>(),
                            dst_set: fset,
                            dst_binding: 8,
                            dst_array_element: 0,
                            descriptor_count: 1,
                            descriptor_type: VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR,
                            p_image_info: null(),
                            p_buffer_info: null(),
                            p_texel_buffer_view: null(),
                        },
                    ];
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

        Ok(Self {
            inject_pso,
            march_pso,
            desc_pool,
            desc_sets: [[flat_sets[0], flat_sets[1]], [flat_sets[2], flat_sets[3]]],
            uni_up,
            vol_up,
            hist_bufs: [hist_a, hist_b],
            integ_buf,
            dummy_u32_buf,
            parity: 0,
            fog_volumes: Vec::new(),
        })
    }

    pub(super) const fn integrated_buffer(&self) -> (VkBuffer, u64) {
        (self.integ_buf.0, RT_FROXEL_BYTES)
    }

    pub(super) fn should_run(&self, frame_uni: &GpuFrameUniforms) -> bool {
        !self.fog_volumes.is_empty() || frame_uni.sun_color_fog_density[3] > 0.002
    }

    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub(super) unsafe fn record_dispatches(
        &mut self,
        hw: &VulkanHardwareRuntime,
        cmd_buf: VkCommandBuffer,
        slot_idx: usize,
        frame_uni: &GpuFrameUniforms,
        render_w: u32,
        render_h: u32,
        light_count: u32,
        frame_idx: u32,
        camera_cut: bool,
    ) {
        let v_cnt = self.fog_volumes.len().min(MAX_GPU_FOG_VOLUMES);
        let parity = self.parity & 1;
        let funi = GpuRtFroxelUniforms {
            prev_view_proj: frame_uni.prev_view_proj,
            cam_eye_fov: frame_uni.camera_eye_fov,
            cam_forward_aspect: frame_uni.camera_forward_aspect,
            cam_right_near: [
                frame_uni.camera_right_exposure[0],
                frame_uni.camera_right_exposure[1],
                frame_uni.camera_right_exposure[2],
                0.25,
            ],
            cam_up_far: [
                frame_uni.camera_up_time[0],
                frame_uni.camera_up_time[1],
                frame_uni.camera_up_time[2],
                120.0,
            ],
            sun_dir_lux: frame_uni.sun_dir_lux,
            sun_color_base_sigma: frame_uni.sun_color_fog_density,
            height_aniso_sky: [
                frame_uni.fog_params[0],
                frame_uni.fog_params[1],
                frame_uni.fog_params[3],
                if frame_idx == 0 || camera_cut {
                    0.0
                } else {
                    0.85
                },
            ],
            counts: [
                render_w,
                render_h,
                (v_cnt as u32) | (light_count.min(64) << 8),
                frame_idx & 0xFFFF,
            ],
        };
        let rw_bar = VkMemoryBarrier {
            s_type: STYPE_MEMORY_BARRIER,
            p_next: null(),
            src_access_mask: VK_ACCESS_SHADER_WRITE_BIT,
            dst_access_mask: VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
        };
        // SAFETY: `GpuRtFroxelUniforms` and `GpuFogVolume` are `#[repr(C, align(16))]` PODs;
        // slot `slot_idx` has completed its N-2 fence wait.
        unsafe {
            self.uni_up[slot_idx].write_bytes(std::slice::from_raw_parts(
                addr_of!(funi).cast::<u8>(),
                size_of::<GpuRtFroxelUniforms>(),
            ));
            if v_cnt > 0 {
                self.vol_up[slot_idx].write_bytes(std::slice::from_raw_parts(
                    self.fog_volumes.as_ptr().cast::<u8>(),
                    v_cnt * size_of::<GpuFogVolume>(),
                ));
            }
            let fset = self.desc_sets[slot_idx][parity];
            (hw.dev_fns.cmd_bind_pipeline)(
                cmd_buf,
                VK_PIPELINE_BIND_POINT_COMPUTE,
                self.inject_pso.pipeline,
            );
            (hw.dev_fns.cmd_bind_descriptor_sets)(
                cmd_buf,
                VK_PIPELINE_BIND_POINT_COMPUTE,
                self.inject_pso.pipe_layout,
                0,
                1,
                addr_of!(fset),
                0,
                null(),
            );
            (hw.dev_fns.cmd_dispatch)(cmd_buf, 10, 6, 48);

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
            (hw.dev_fns.cmd_bind_pipeline)(
                cmd_buf,
                VK_PIPELINE_BIND_POINT_COMPUTE,
                self.march_pso.pipeline,
            );
            (hw.dev_fns.cmd_bind_descriptor_sets)(
                cmd_buf,
                VK_PIPELINE_BIND_POINT_COMPUTE,
                self.march_pso.pipe_layout,
                0,
                1,
                addr_of!(fset),
                0,
                null(),
            );
            (hw.dev_fns.cmd_dispatch)(cmd_buf, 10, 6, 1);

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
        self.parity ^= 1;
    }

    pub(super) unsafe fn destroy(&mut self, hw: &VulkanHardwareRuntime) {
        // SAFETY: Caller has waited for GPU idle; releases owned PSOs, pool, and buffers once.
        unsafe {
            if self.desc_pool != 0 {
                (hw.dev_fns.destroy_descriptor_pool)(hw.device, self.desc_pool, null());
                self.desc_pool = 0;
            }
            for pso in [&self.inject_pso, &self.march_pso] {
                (hw.dev_fns.destroy_pipeline)(hw.device, pso.pipeline, null());
                (hw.dev_fns.destroy_pipeline_layout)(hw.device, pso.pipe_layout, null());
                (hw.dev_fns.destroy_descriptor_set_layout)(hw.device, pso.dsl, null());
                (hw.dev_fns.destroy_shader_module)(hw.device, pso.shader_mod, null());
            }
            for up in self.uni_up.iter().chain(self.vol_up.iter()) {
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
            for (b, m) in [
                self.hist_bufs[0],
                self.hist_bufs[1],
                self.integ_buf,
                self.dummy_u32_buf,
            ] {
                if b != 0 {
                    (hw.dev_fns.destroy_buffer)(hw.device, b, null());
                }
                if m != 0 {
                    (hw.dev_fns.free_memory)(hw.device, m, null());
                }
            }
        }
    }
}

// ============================================================================
// Dual-Kawase 5-Mip Physically Based HDR Bloom Pyramid
// ============================================================================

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

pub(super) struct DualKawaseBloomState {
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
    pub(super) fn create(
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

    pub(super) const fn mip0_buffer(&self) -> (VkBuffer, u64) {
        (self.mip_bufs[0].0, self.mip_bufs[0].2)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn resize_and_rebind(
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
    pub(super) unsafe fn record_dispatches(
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

    pub(super) unsafe fn destroy(&mut self, hw: &VulkanHardwareRuntime) {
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

// ============================================================================
// GPU Compute Foliage & Grass Wind Deformation (`csDeformFoliageWind`)
// ============================================================================

pub(super) struct QueuedFoliageWindJob {
    pub(super) mesh_index: usize,
    pub(super) wind_vel: [f32; 2],
    pub(super) curr_time: f32,
    pub(super) prev_time: f32,
    pub(super) gust_strength: f32,
    pub(super) stiffness: f32,
    pub(super) mesh_phase: f32,
    pub(super) bend_scale: f32,
}

pub(super) struct FoliageWindGpuState {
    wind_pso: CachedComputePso,
    desc_pool: VkDescriptorPool,
    desc_sets: [VkDescriptorSet; 2],
    bind_upload: PersistentUploadBuf,
    bind_cursor: u32,
    mesh_ranges: BTreeMap<usize, (u32, u32)>,
    jobs_up: [PersistentUploadBuf; 2],
    gusts_up: [PersistentUploadBuf; 2],
    pub(super) anomaly_gusts: Vec<GpuAnomalyGust>,
    pub(super) queued_jobs: Vec<QueuedFoliageWindJob>,
}

impl FoliageWindGpuState {
    #[allow(clippy::too_many_lines)]
    pub(super) fn create(
        hw: &VulkanHardwareRuntime,
        wind_spirv: &[u8],
        verts_buf: VkBuffer,
        verts_size: u64,
        deform_gpu_pos_buf: VkBuffer,
        deform_gpu_pos_cap: u64,
        bind_cap_bytes: usize,
    ) -> Result<Self, RhiError> {
        let bindings = [
            sbo_binding(0),
            sbo_binding(1),
            sbo_binding(2),
            sbo_binding(3),
            sbo_binding(4),
        ];
        let wind_pso = compile_cached_pso(hw, wind_spirv, "csDeformFoliageWind", &bindings)?;
        let bind_upload = alloc_persistent_upload(
            hw,
            bind_cap_bytes.max(64 * 1024),
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            None,
        )?;
        let jobs_cap = MAX_FOLIAGE_WIND_JOBS * size_of::<GpuFoliageWindJob>();
        let gusts_cap = MAX_ANOMALY_GUSTS * size_of::<GpuAnomalyGust>();
        let jobs_up = [
            alloc_persistent_upload(hw, jobs_cap, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, None)?,
            alloc_persistent_upload(hw, jobs_cap, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, None)?,
        ];
        let gusts_up = [
            alloc_persistent_upload(hw, gusts_cap, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, None)?,
            alloc_persistent_upload(hw, gusts_cap, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, None)?,
        ];

        let mut desc_pool: VkDescriptorPool = 0;
        let mut desc_sets = [0u64; 2];
        // SAFETY: Allocates 2 per-slot descriptor sets and binds foliage wind SSBOs.
        unsafe {
            let pool_sz = VkDescriptorPoolSize {
                ty: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                descriptor_count: 10,
            };
            let dp_ci = VkDescriptorPoolCreateInfo {
                s_type: STYPE_DESCRIPTOR_POOL_CREATE_INFO,
                p_next: null(),
                flags: 0,
                max_sets: 2,
                pool_size_count: 1,
                p_pool_sizes: addr_of!(pool_sz),
            };
            let _ = (hw.dev_fns.create_descriptor_pool)(
                hw.device,
                addr_of!(dp_ci),
                null(),
                addr_of_mut!(desc_pool),
            );
            let dsls = [wind_pso.dsl; 2];
            let ai = VkDescriptorSetAllocateInfo {
                s_type: STYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
                p_next: null(),
                descriptor_pool: desc_pool,
                descriptor_set_count: 2,
                p_set_layouts: dsls.as_ptr(),
            };
            let _ = (hw.dev_fns.allocate_descriptor_sets)(
                hw.device,
                addr_of!(ai),
                desc_sets.as_mut_ptr(),
            );
            for slot in 0..2 {
                let b0 = VkDescriptorBufferInfo {
                    buffer: jobs_up[slot].buf,
                    offset: 0,
                    range: jobs_up[slot].cap_bytes as u64,
                };
                let b1 = VkDescriptorBufferInfo {
                    buffer: bind_upload.buf,
                    offset: 0,
                    range: bind_upload.cap_bytes as u64,
                };
                let b2 = VkDescriptorBufferInfo {
                    buffer: gusts_up[slot].buf,
                    offset: 0,
                    range: gusts_up[slot].cap_bytes as u64,
                };
                let b3 = VkDescriptorBufferInfo {
                    buffer: verts_buf,
                    offset: 0,
                    range: verts_size,
                };
                let b4 = VkDescriptorBufferInfo {
                    buffer: deform_gpu_pos_buf,
                    offset: 0,
                    range: deform_gpu_pos_cap,
                };
                let writes = [
                    sbo_write(desc_sets[slot], 0, addr_of!(b0)),
                    sbo_write(desc_sets[slot], 1, addr_of!(b1)),
                    sbo_write(desc_sets[slot], 2, addr_of!(b2)),
                    sbo_write(desc_sets[slot], 3, addr_of!(b3)),
                    sbo_write(desc_sets[slot], 4, addr_of!(b4)),
                ];
                (hw.dev_fns.update_descriptor_sets)(
                    hw.device,
                    writes.len() as u32,
                    writes.as_ptr(),
                    0,
                    null(),
                );
            }
        }

        Ok(Self {
            wind_pso,
            desc_pool,
            desc_sets,
            bind_upload,
            bind_cursor: 0,
            mesh_ranges: BTreeMap::new(),
            jobs_up,
            gusts_up,
            anomaly_gusts: Vec::new(),
            queued_jobs: Vec::new(),
        })
    }

    pub(super) fn register_mesh(
        &mut self,
        mesh_index: usize,
        expected_vcount: u32,
        bind_verts: &[GpuFoliageBindVertex],
    ) -> Result<(), RhiError> {
        if self.mesh_ranges.contains_key(&mesh_index) {
            return Ok(());
        }
        if bind_verts.len() != expected_vcount as usize {
            return Err(RhiError::InvalidDescriptorSlot);
        }
        let byte_off = (self.bind_cursor as usize) * size_of::<GpuFoliageBindVertex>();
        let byte_len = std::mem::size_of_val(bind_verts);
        if byte_off + byte_len > self.bind_upload.cap_bytes {
            return Err(RhiError::OutOfDeviceMemory);
        }
        // SAFETY: `GpuFoliageBindVertex` is a 48-byte `#[repr(C, align(16))]` POD struct.
        let bytes =
            unsafe { std::slice::from_raw_parts(bind_verts.as_ptr().cast::<u8>(), byte_len) };
        self.bind_upload.write_at(byte_off, bytes);
        let first = self.bind_cursor;
        self.bind_cursor += bind_verts.len() as u32;
        self.mesh_ranges
            .insert(mesh_index, (first, bind_verts.len() as u32));
        Ok(())
    }

    pub(super) fn has_mesh(&self, mesh_index: usize) -> bool {
        self.mesh_ranges.contains_key(&mesh_index)
    }

    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub(super) unsafe fn record_dispatches_and_refit(
        &mut self,
        guard: &VulkanHardwareRuntime,
        rt: &crate::vk_rt::RtExtensionFns,
        cmd_buf: VkCommandBuffer,
        slot_idx: usize,
        blas_entries: &[PersistentBlasEntry],
        blas_opaque_flags: &[bool],
        blas_deform_offsets: &[(usize, usize)],
        deform_gpu_pos_buf: VkBuffer,
        deform_gpu_pos_cap: u64,
        deform_scratch_addr: u64,
        deform_scratch_cap: u64,
    ) -> u64 {
        if self.queued_jobs.is_empty() {
            return 0;
        }
        let queued = std::mem::take(&mut self.queued_jobs);
        let gust_count = self.anomaly_gusts.len().min(MAX_ANOMALY_GUSTS);
        let mut gpu_jobs: Vec<GpuFoliageWindJob> =
            Vec::with_capacity(queued.len().min(MAX_FOLIAGE_WIND_JOBS));
        let mut refit_meshes: Vec<usize> = Vec::with_capacity(queued.len());
        let mut max_verts = 0u32;

        for qj in queued {
            if gpu_jobs.len() >= MAX_FOLIAGE_WIND_JOBS {
                break;
            }
            let Some(&(first_bv, v_cnt)) = self.mesh_ranges.get(&qj.mesh_index) else {
                continue;
            };
            let Some(entry) = blas_entries.get(qj.mesh_index) else {
                continue;
            };
            let pos_off = blas_deform_offsets[qj.mesh_index].0;
            if (pos_off as u64) + u64::from(v_cnt) * 12 > deform_gpu_pos_cap {
                continue;
            }
            gpu_jobs.push(GpuFoliageWindJob {
                first_bind_vert: first_bv,
                vertex_count: v_cnt,
                first_packed_vert: entry.first_vtx,
                first_deform_vert: (pos_off / 12) as u32,
                job_count: 0,
                gust_count: gust_count as u32,
                pad0: 0,
                pad1: 0,
                wind_dir_time: [qj.wind_vel[0], qj.wind_vel[1], qj.curr_time, qj.prev_time],
                gust_stiffness: [
                    qj.gust_strength,
                    qj.stiffness.max(0.25),
                    qj.mesh_phase,
                    qj.bend_scale,
                ],
            });
            refit_meshes.push(qj.mesh_index);
            max_verts = max_verts.max(v_cnt);
        }

        if gpu_jobs.is_empty() || max_verts == 0 {
            return 0;
        }
        let jc = gpu_jobs.len() as u32;
        for gj in &mut gpu_jobs {
            gj.job_count = jc;
        }
        // SAFETY: Stages POD jobs & anomaly gusts, dispatches `csDeformFoliageWind`, copies
        // deformed positions into BLAS vertex buffers, and emits batched BLAS refits.
        unsafe {
            self.jobs_up[slot_idx].write_bytes(std::slice::from_raw_parts(
                gpu_jobs.as_ptr().cast::<u8>(),
                gpu_jobs.len() * size_of::<GpuFoliageWindJob>(),
            ));
            if gust_count > 0 {
                self.gusts_up[slot_idx].write_bytes(std::slice::from_raw_parts(
                    self.anomaly_gusts.as_ptr().cast::<u8>(),
                    gust_count * size_of::<GpuAnomalyGust>(),
                ));
            }
            let pre_bar = VkMemoryBarrier {
                s_type: STYPE_MEMORY_BARRIER,
                p_next: null(),
                src_access_mask: VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT,
                dst_access_mask: VK_ACCESS_SHADER_WRITE_BIT,
            };
            (guard.dev_fns.cmd_pipeline_barrier)(
                cmd_buf,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                0,
                1,
                addr_of!(pre_bar).cast::<c_void>(),
                0,
                null(),
                0,
                null(),
            );
            (guard.dev_fns.cmd_bind_pipeline)(
                cmd_buf,
                VK_PIPELINE_BIND_POINT_COMPUTE,
                self.wind_pso.pipeline,
            );
            let set = self.desc_sets[slot_idx];
            (guard.dev_fns.cmd_bind_descriptor_sets)(
                cmd_buf,
                VK_PIPELINE_BIND_POINT_COMPUTE,
                self.wind_pso.pipe_layout,
                0,
                1,
                addr_of!(set),
                0,
                null(),
            );
            (guard.dev_fns.cmd_dispatch)(cmd_buf, max_verts.div_ceil(64), jc, 1);

            let post_bar = VkMemoryBarrier {
                s_type: STYPE_MEMORY_BARRIER,
                p_next: null(),
                src_access_mask: VK_ACCESS_SHADER_WRITE_BIT,
                dst_access_mask: VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_SHADER_READ_BIT,
            };
            (guard.dev_fns.cmd_pipeline_barrier)(
                cmd_buf,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                0,
                1,
                addr_of!(post_bar).cast::<c_void>(),
                0,
                null(),
                0,
                null(),
            );

            for &mi in &refit_meshes {
                let entry = &blas_entries[mi];
                let pos_off = blas_deform_offsets[mi].0;
                let pos_copy = VkBufferCopy {
                    src_offset: pos_off as u64,
                    dst_offset: 0,
                    size: u64::from(entry.vertex_count) * 12,
                };
                (guard.dev_fns.cmd_copy_buffer)(
                    cmd_buf,
                    deform_gpu_pos_buf,
                    entry.vtx_buf,
                    1,
                    addr_of!(pos_copy),
                );
            }

            let copy_bar = VkMemoryBarrier {
                s_type: STYPE_MEMORY_BARRIER,
                p_next: null(),
                src_access_mask: VK_ACCESS_TRANSFER_WRITE_BIT,
                dst_access_mask: VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_AS_READ_BIT_KHR,
            };
            (guard.dev_fns.cmd_pipeline_barrier)(
                cmd_buf,
                VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_PIPELINE_STAGE_AS_BUILD_BIT_KHR,
                0,
                1,
                addr_of!(copy_bar).cast::<c_void>(),
                0,
                null(),
                0,
                null(),
            );

            emit_batched_blas_refits(
                guard,
                rt,
                cmd_buf,
                &refit_meshes,
                blas_entries,
                blas_opaque_flags,
                false,
                false,
                deform_scratch_addr,
                deform_scratch_cap,
            )
        }
    }

    pub(super) unsafe fn destroy(&mut self, hw: &VulkanHardwareRuntime) {
        // SAFETY: Caller has waited for GPU idle; releases owned PSO, pool, and upload buffers once.
        unsafe {
            if self.desc_pool != 0 {
                (hw.dev_fns.destroy_descriptor_pool)(hw.device, self.desc_pool, null());
                self.desc_pool = 0;
            }
            (hw.dev_fns.destroy_pipeline)(hw.device, self.wind_pso.pipeline, null());
            (hw.dev_fns.destroy_pipeline_layout)(hw.device, self.wind_pso.pipe_layout, null());
            (hw.dev_fns.destroy_descriptor_set_layout)(hw.device, self.wind_pso.dsl, null());
            (hw.dev_fns.destroy_shader_module)(hw.device, self.wind_pso.shader_mod, null());
            for up in std::iter::once(&self.bind_upload)
                .chain(self.jobs_up.iter())
                .chain(self.gusts_up.iter())
            {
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
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vk_renderer::{RendererFrameDesc, RendererInitDesc};
    use crate::{GpuRtMeshAsset, GpuRtMeshInstance, Vulkan13Device};
    use monorok_rhi::{GpuMaterial, GpuPunctualLight, GraphicsDevice};
    use monorok_shader::{ShaderCompileRequest, ShaderStage, ShaderTarget, SlangCompiler};
    use std::path::Path;

    #[test]
    #[allow(clippy::too_many_lines)]
    fn live_vulkan_aaa_passes_execute_cleanly_end_to_end() {
        let mut compiler = SlangCompiler::discover();
        if !compiler.is_available() {
            return;
        }
        let Some(mut gpu) = Vulkan13Device::try_new_hardware(true) else {
            return;
        };
        if !gpu.capabilities().hardware_ray_tracing {
            return;
        }
        let shaders = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .join("shaders");
        let pbr = shaders.join("pbr_gi_post.slang");
        let ui = shaders.join("ui_msdf_composite.slang");
        let froxel_rt = shaders.join("froxel_fog_rt.slang");
        let froxel = shaders.join("froxel_fog.slang");
        let skin = shaders.join("gpu_skinning.slang");

        let reqs = [
            ("csEmitCausticPhotons", pbr.as_path()),
            ("csPrimaryReStirGiVolumetrics", pbr.as_path()),
            ("csBuildLuminanceHistogram", pbr.as_path()),
            ("csResolveLuminanceHistogram", pbr.as_path()),
            ("csSvgfAtrousWavelet", pbr.as_path()),
            ("csSvgfTemporalAndCinematicPost", pbr.as_path()),
            ("csBinUiTiles", ui.as_path()),
            ("csCompositeUiAndMsdf", ui.as_path()),
            ("csGenerateSkyLut", pbr.as_path()),
            ("csSvgfTemporalReproject", pbr.as_path()),
            ("csBloomDownsampleKaris", pbr.as_path()),
            ("csBloomUpsampleDualKawase", pbr.as_path()),
            ("csInjectAndTemporalFroxelFogRt", froxel_rt.as_path()),
            ("csMarchFroxelRayTransmittance", froxel.as_path()),
            ("csDeformFoliageWind", skin.as_path()),
        ];
        let compile_reqs: Vec<ShaderCompileRequest<'_>> = reqs
            .iter()
            .map(|&(entry, file)| ShaderCompileRequest {
                shader_file: file,
                include_dir: Some(&shaders),
                entry_point: entry,
                stage: ShaderStage::Compute,
                target: ShaderTarget::Spirv1_5,
            })
            .collect();
        let blobs: Vec<Vec<u8>> = compiler
            .compile_files_parallel(&compile_reqs)
            .into_iter()
            .map(|r| r.expect("compile shader").bytecode)
            .collect();

        // Mesh 0: static ground quad; Mesh 1: deformable grass blade triangle for csDeformFoliageWind.
        let floor_mesh = GpuRtMeshAsset {
            positions: vec![
                [-6.0, 0.0, -6.0],
                [6.0, 0.0, -6.0],
                [6.0, 0.0, 6.0],
                [-6.0, 0.0, 6.0],
            ],
            normals: vec![[0.0, 1.0, 0.0]; 4],
            uvs: vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
            indices: vec![0, 1, 2, 0, 2, 3],
        };
        let grass_mesh = GpuRtMeshAsset {
            positions: vec![[-0.2, 0.0, -2.0], [0.2, 0.0, -2.0], [0.0, 0.9, -2.0]],
            normals: vec![[0.0, 0.2, 0.98]; 3],
            uvs: vec![[0.0, 1.0], [1.0, 1.0], [0.5, 0.0]],
            indices: vec![0, 1, 2],
        };
        let mat_floor = GpuMaterial {
            base_color: [0.65, 0.65, 0.68, 1.0],
            emissive_metallic: [0.0, 0.0, 0.0, 0.05],
            rough_uv_cutoff_coat: [0.45, 2.0, 0.0, 0.15],
            coat_rough_sheen_subsurf: [0.12, 0.0, 0.45, 0.0],
            tiles: [u32::MAX, u32::MAX, u32::MAX, 0],
            splat_detail_tiles: [u32::MAX; 4],
            splat_params: [0.0; 4],
        };
        let mat_foliage = GpuMaterial {
            base_color: [0.18, 0.48, 0.14, 1.0],
            emissive_metallic: [0.0, 0.0, 0.0, 0.0],
            rough_uv_cutoff_coat: [0.55, 1.0, 0.0, 0.0],
            coat_rough_sheen_subsurf: [0.12, 0.0, 0.45, 0.72],
            tiles: [u32::MAX, u32::MAX, u32::MAX, 0],
            splat_detail_tiles: [u32::MAX; 4],
            splat_params: [0.0; 4],
        };
        let atlas_rgba = vec![200u8; 32 * 32 * 4];
        let mut renderer = gpu
            .create_renderer(&RendererInitDesc {
                photon_spirv: &blobs[0],
                photon_entry: "csEmitCausticPhotons",
                rt_spirv: &blobs[1],
                rt_entry: "csPrimaryReStirGiVolumetrics",
                hist_build_spirv: &blobs[2],
                hist_build_entry: "csBuildLuminanceHistogram",
                hist_resolve_spirv: &blobs[3],
                hist_resolve_entry: "csResolveLuminanceHistogram",
                atrous_spirv: Some(&blobs[4]),
                atrous_entry: "csSvgfAtrousWavelet",
                post_spirv: &blobs[5],
                post_entry: "csSvgfTemporalAndCinematicPost",
                ui_bin_spirv: &blobs[6],
                ui_bin_entry: "csBinUiTiles",
                ui_spirv: &blobs[7],
                ui_entry: "csCompositeUiAndMsdf",
                width: 64,
                height: 64,
                meshes: &[floor_mesh, grass_mesh],
                deformable_flags: &[false, true],
                opaque_flags: &[true, true],
                materials: &[mat_floor, mat_foliage],
                pbr_atlas_w: 32,
                pbr_atlas_h: 32,
                pbr_atlas_tile_px: 16,
                pbr_atlas_rgba8: &atlas_rgba,
                msdf_atlas_w: 32,
                msdf_atlas_h: 32,
                msdf_atlas_rgba8: &atlas_rgba,
            })
            .expect("create VulkanRenderer");

        renderer.enable_sky_lut(&blobs[8]).expect("enable_sky_lut");
        renderer
            .enable_temporal_reproject(&blobs[9])
            .expect("enable_temporal_reproject");
        renderer
            .enable_dual_kawase_bloom(&blobs[10], &blobs[11])
            .expect("enable_dual_kawase_bloom");
        renderer
            .enable_rt_froxel_fog(&blobs[12], &blobs[13])
            .expect("enable_rt_froxel_fog");
        renderer
            .enable_foliage_wind(&blobs[14])
            .expect("enable_foliage_wind");
        renderer.set_rain_wetness_overrides(0.92, 0.72);
        renderer.set_fog_volumes(&[GpuFogVolume::sphere(
            monorok_core::Vec3::new(0.0, 1.0, -2.5),
            3.0,
            [0.85, 0.90, 0.95],
            0.05,
            [0.02, 0.04, 0.06],
            0.65,
        )]);
        let bind_grass = [
            GpuFoliageBindVertex {
                position: [-0.2, 0.0, -2.0],
                u: 0.0,
                normal: [0.0, 0.2, 0.98],
                v: 1.0,
                bend_weight: 0.0,
                branch_phase: 0.0,
                leaf_flutter: 0.0,
                packed_color: 0xFFFF_FFFF,
            },
            GpuFoliageBindVertex {
                position: [0.2, 0.0, -2.0],
                u: 1.0,
                normal: [0.0, 0.2, 0.98],
                v: 1.0,
                bend_weight: 0.0,
                branch_phase: 0.0,
                leaf_flutter: 0.0,
                packed_color: 0xFFFF_FFFF,
            },
            GpuFoliageBindVertex {
                position: [0.0, 0.9, -2.0],
                u: 0.5,
                normal: [0.0, 0.2, 0.98],
                v: 0.0,
                bend_weight: 1.0,
                branch_phase: 0.25,
                leaf_flutter: 0.4,
                packed_color: 0xFFFF_FFFF,
            },
        ];
        renderer
            .register_foliage_wind_mesh(1, &bind_grass)
            .expect("register_foliage_wind_mesh");
        renderer.set_anomaly_gusts(&[GpuAnomalyGust {
            pos_radius: [0.0, 0.5, -2.0, 4.0],
            strength_phase_pad: [1.2, 0.6, 0.0, 0.0],
        }]);

        let ident = [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ];
        let instances = [
            GpuRtMeshInstance {
                mesh_index: 0,
                material_index: 0,
                custom_id: 1,
                cast_shadows: true,
                force_opaque: true,
                transform_3x4: ident,
                prev_transform_3x4: ident,
            },
            GpuRtMeshInstance {
                mesh_index: 1,
                material_index: 1,
                custom_id: 2,
                cast_shadows: true,
                force_opaque: true,
                transform_3x4: ident,
                prev_transform_3x4: ident,
            },
        ];
        let light = GpuPunctualLight {
            pos_range: [0.0, 2.5, -1.5, 14.0],
            color_intensity: [1.0, 0.85, 0.65, 25.0],
            dir_inner_cos: [0.0, -1.0, 0.0, -2.0],
            outer_radius_shadow_vol: [-2.0, 0.1, 1.0, 1.0],
        };
        let mut uni = GpuFrameUniforms {
            camera_eye_fov: [0.0, 1.4, 2.0, 0.577],
            camera_forward_aspect: [0.0, -0.24, -0.97, 1.0],
            camera_right_exposure: [1.0, 0.0, 0.0, 0.0],
            camera_up_time: [0.0, 0.97, -0.24, 1.0],
            sun_dir_lux: [0.35, 0.82, 0.45, 2.8],
            sun_color_fog_density: [1.0, 0.94, 0.86, 0.015],
            fog_params: [0.08, 0.62, 1.0, 0.85],
            post_params0: [0.30, 0.001, 0.25, 0.01],
            post_params1: [6.0, 0.0, 0.2, 2.0],
            counts_and_flags: [
                64,
                64,
                1,
                GpuFrameUniforms::FLAG_CAMERA_CUT_RESET
                    | GpuFrameUniforms::FLAG_ENABLE_RT_REFLECTIONS
                    | GpuFrameUniforms::FLAG_ENABLE_VOLUMETRIC_GOD_RAYS,
            ],
            ..GpuFrameUniforms::default()
        };

        for frame_i in 0..2u32 {
            if frame_i > 0 {
                uni.counts_and_flags[3] &= !GpuFrameUniforms::FLAG_CAMERA_CUT_RESET;
                uni.camera_up_time[3] = 1.0 + (frame_i as f32) * 0.016;
            }
            renderer
                .queue_foliage_wind_dispatch(
                    1,
                    [2.5, 1.2],
                    uni.camera_up_time[3],
                    uni.camera_up_time[3] - 0.016,
                    0.8,
                    1.0,
                    0.0,
                    0.35,
                )
                .expect("queue_foliage_wind_dispatch");
            let rgba = renderer
                .render_frame(&RendererFrameDesc {
                    uniforms: &uni,
                    instances: &instances,
                    lights: &[light],
                    surface_stamps: &[],
                    ui_quad_count: 0,
                    ui_quads_bytes: &[],
                    ui_glyph_count: 0,
                    ui_glyphs_bytes: &[],
                    overlay_rgba: None,
                    present_to_swapchain: false,
                    readback_rgba: true,
                })
                .expect("render_frame")
                .expect("readback_rgba");
            assert_eq!(rgba.len(), 64 * 64 * 4);
            let nonzero = rgba
                .chunks_exact(4)
                .filter(|p| p[0] > 0 || p[1] > 0 || p[2] > 0)
                .count();
            assert!(
                nonzero > 1000,
                "frame {frame_i}: expected lit rendered pixels, got {nonzero}"
            );
        }
        assert!(renderer.blas_refits_executed() >= 2);
    }
}
