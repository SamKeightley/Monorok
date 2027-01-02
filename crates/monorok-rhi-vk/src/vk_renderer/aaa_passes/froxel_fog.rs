use std::ffi::c_void;
use std::mem::size_of;
use std::ptr::{addr_of, addr_of_mut, null};

use monorok_rhi::{GpuFogVolume, GpuFrameUniforms, RhiError, MAX_GPU_FOG_VOLUMES};

use crate::vk_common::{compile_cached_pso, CachedComputePso};
use crate::vk_hal::imp::{
    VkBuffer, VkCommandBuffer, VkDescriptorBufferInfo, VkDescriptorPool,
    VkDescriptorPoolCreateInfo, VkDescriptorPoolSize, VkDescriptorSet, VkDescriptorSetAllocateInfo,
    VkDescriptorSetLayoutBinding, VkDeviceMemory, VkMemoryBarrier, VkWriteDescriptorSet,
    VulkanHardwareRuntime, STYPE_DESCRIPTOR_POOL_CREATE_INFO, STYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
    STYPE_MEMORY_BARRIER, STYPE_WRITE_DESCRIPTOR_SET, VK_ACCESS_SHADER_READ_BIT,
    VK_ACCESS_SHADER_WRITE_BIT, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
    VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_PIPELINE_BIND_POINT_COMPUTE,
    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_SHADER_STAGE_COMPUTE_BIT,
};
use crate::vk_rt::{
    VkAccelerationStructureKHR, VkWriteDescriptorSetAsKHR, STYPE_WRITE_DESC_SET_AS_KHR,
    VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR,
};

use super::super::types::{alloc_persistent_upload, sbo_binding, sbo_write, PersistentUploadBuf};

const RT_FROXEL_COUNT: u64 = 80 * 45 * 48;
const RT_FROXEL_BYTES: u64 = RT_FROXEL_COUNT * 16;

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
pub(in crate::vk_renderer) struct RtFroxelFogState {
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
    pub(in crate::vk_renderer) fog_volumes: Vec<GpuFogVolume>,
}

impl RtFroxelFogState {
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub(in crate::vk_renderer) fn create(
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

    pub(in crate::vk_renderer) const fn integrated_buffer(&self) -> (VkBuffer, u64) {
        (self.integ_buf.0, RT_FROXEL_BYTES)
    }

    pub(in crate::vk_renderer) fn should_run(&self, frame_uni: &GpuFrameUniforms) -> bool {
        !self.fog_volumes.is_empty() || frame_uni.sun_color_fog_density[3] > 0.002
    }

    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub(in crate::vk_renderer) unsafe fn record_dispatches(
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

    pub(in crate::vk_renderer) unsafe fn destroy(&mut self, hw: &VulkanHardwareRuntime) {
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
