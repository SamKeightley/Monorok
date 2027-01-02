use std::collections::BTreeMap;
use std::ffi::c_void;
use std::mem::size_of;
use std::ptr::{addr_of, addr_of_mut, null};

use monorok_rhi::{GpuAnomalyGust, GpuFoliageBindVertex, GpuFoliageWindJob, RhiError};

use crate::vk_common::{compile_cached_pso, CachedComputePso, PersistentBlasEntry};
use crate::vk_hal::imp::{
    VkBuffer, VkBufferCopy, VkCommandBuffer, VkDescriptorBufferInfo, VkDescriptorPool,
    VkDescriptorPoolCreateInfo, VkDescriptorPoolSize, VkDescriptorSet, VkDescriptorSetAllocateInfo,
    VkMemoryBarrier, VulkanHardwareRuntime, STYPE_DESCRIPTOR_POOL_CREATE_INFO,
    STYPE_DESCRIPTOR_SET_ALLOCATE_INFO, STYPE_MEMORY_BARRIER, VK_ACCESS_SHADER_READ_BIT,
    VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
    VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_PIPELINE_BIND_POINT_COMPUTE,
    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
};

use super::super::types::{
    alloc_persistent_upload, emit_batched_blas_refits, sbo_binding, sbo_write, PersistentUploadBuf,
    VK_ACCESS_AS_READ_BIT_KHR, VK_ACCESS_TRANSFER_READ_BIT, VK_PIPELINE_STAGE_AS_BUILD_BIT_KHR,
};

const MAX_FOLIAGE_WIND_JOBS: usize = 256;
const MAX_ANOMALY_GUSTS: usize = 16;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::vk_renderer) struct FoliageMeshRange {
    pub(in crate::vk_renderer) first: u32,
    pub(in crate::vk_renderer) cap_count: u32,
    pub(in crate::vk_renderer) active_count: u32,
}

/// Resolves the bind-pose SSBO vertex offset for `mesh_index` with `count` vertices.
///
/// Reuses the existing slice in-place when `mesh_index` is already registered and
/// `count <= cap_count`, updating `active_count` without advancing `bind_cursor`. Allocates a
/// fresh slice at `bind_cursor` when first registered or when a recycled chunk grows larger than
/// its previously reserved capacity.
pub(in crate::vk_renderer) fn plan_foliage_mesh_slot(
    mesh_ranges: &mut BTreeMap<usize, FoliageMeshRange>,
    bind_cursor: &mut u32,
    cap_verts: u32,
    mesh_index: usize,
    count: u32,
) -> Result<u32, RhiError> {
    if let Some(existing) = mesh_ranges.get_mut(&mesh_index) {
        if count <= existing.cap_count {
            existing.active_count = count;
            return Ok(existing.first);
        }
    }
    let first = *bind_cursor;
    let end = first
        .checked_add(count)
        .ok_or(RhiError::OutOfDeviceMemory)?;
    if end > cap_verts {
        return Err(RhiError::OutOfDeviceMemory);
    }
    *bind_cursor = end;
    mesh_ranges.insert(
        mesh_index,
        FoliageMeshRange {
            first,
            cap_count: count,
            active_count: count,
        },
    );
    Ok(first)
}

pub(in crate::vk_renderer) struct QueuedFoliageWindJob {
    pub(in crate::vk_renderer) mesh_index: usize,
    pub(in crate::vk_renderer) wind_vel: [f32; 2],
    pub(in crate::vk_renderer) curr_time: f32,
    pub(in crate::vk_renderer) prev_time: f32,
    pub(in crate::vk_renderer) gust_strength: f32,
    pub(in crate::vk_renderer) stiffness: f32,
    pub(in crate::vk_renderer) mesh_phase: f32,
    pub(in crate::vk_renderer) bend_scale: f32,
}

pub(in crate::vk_renderer) struct FoliageWindGpuState {
    wind_pso: CachedComputePso,
    desc_pool: VkDescriptorPool,
    desc_sets: [VkDescriptorSet; 2],
    bind_upload: PersistentUploadBuf,
    bind_cursor: u32,
    mesh_ranges: BTreeMap<usize, FoliageMeshRange>,
    jobs_up: [PersistentUploadBuf; 2],
    gusts_up: [PersistentUploadBuf; 2],
    pub(in crate::vk_renderer) anomaly_gusts: Vec<GpuAnomalyGust>,
    pub(in crate::vk_renderer) queued_jobs: Vec<QueuedFoliageWindJob>,
}

impl FoliageWindGpuState {
    #[allow(clippy::too_many_lines)]
    pub(in crate::vk_renderer) fn create(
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

    pub(in crate::vk_renderer) fn register_mesh(
        &mut self,
        mesh_index: usize,
        expected_vcount: u32,
        bind_verts: &[GpuFoliageBindVertex],
    ) -> Result<(), RhiError> {
        if bind_verts.len() != expected_vcount as usize {
            return Err(RhiError::InvalidDescriptorSlot);
        }
        let vert_stride = size_of::<GpuFoliageBindVertex>();
        let cap_verts = (self.bind_upload.cap_bytes / vert_stride) as u32;
        let first = plan_foliage_mesh_slot(
            &mut self.mesh_ranges,
            &mut self.bind_cursor,
            cap_verts,
            mesh_index,
            bind_verts.len() as u32,
        )?;
        let byte_off = (first as usize) * vert_stride;
        let byte_len = std::mem::size_of_val(bind_verts);
        // SAFETY: `GpuFoliageBindVertex` is a 48-byte `#[repr(C, align(16))]` POD struct.
        let bytes =
            unsafe { std::slice::from_raw_parts(bind_verts.as_ptr().cast::<u8>(), byte_len) };
        self.bind_upload.write_at(byte_off, bytes);
        Ok(())
    }

    pub(in crate::vk_renderer) fn has_mesh(&self, mesh_index: usize) -> bool {
        self.mesh_ranges.contains_key(&mesh_index)
    }

    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub(in crate::vk_renderer) unsafe fn record_dispatches_and_refit(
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
            let Some(&FoliageMeshRange {
                first: first_bv,
                active_count: v_cnt,
                ..
            }) = self.mesh_ranges.get(&qj.mesh_index)
            else {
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

    pub(in crate::vk_renderer) unsafe fn destroy(&mut self, hw: &VulkanHardwareRuntime) {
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
