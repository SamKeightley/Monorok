use std::mem::size_of;
use std::ptr::{addr_of, addr_of_mut, null};
use std::sync::{Arc, Mutex};

use monorok_rhi::{
    GpuBindSkinVertex, GpuFrameTimings, GpuMaterial, GpuPhysicsSurfaceStamp, GpuPunctualLight,
    RhiError,
};

use crate::vk_common::{
    compile_cached_pso, upload_mipmapped_rgba8_sampled_atlas, upload_rgba8_sampled_atlas,
    upload_sparse_tiled_rgba8_atlas,
};

use crate::vk_hal::imp::{
    VkCommandBuffer, VkCommandBufferAllocateInfo, VkCommandPool, VkCommandPoolCreateInfo,
    VkDescriptorBufferInfo, VkDescriptorImageInfo, VkDescriptorPool, VkDescriptorPoolCreateInfo,
    VkDescriptorPoolSize, VkDescriptorSet, VkDescriptorSetAllocateInfo, VkDescriptorSetLayout,
    VkDescriptorSetLayoutBinding, VkDescriptorSetLayoutCreateInfo, VkQueryPool,
    VkQueryPoolCreateInfo, VkSemaphore, VkSemaphoreCreateInfo, VkWriteDescriptorSet,
    VulkanHardwareRuntime, STYPE_COMMAND_BUFFER_ALLOCATE_INFO, STYPE_COMMAND_POOL_CREATE_INFO,
    STYPE_DESCRIPTOR_POOL_CREATE_INFO, STYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
    STYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, STYPE_QUERY_POOL_CREATE_INFO,
    STYPE_SEMAPHORE_CREATE_INFO, STYPE_WRITE_DESCRIPTOR_SET, VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT,
    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
    VK_COMMAND_BUFFER_LEVEL_PRIMARY, VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
    VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, VK_DESCRIPTOR_TYPE_SAMPLER,
    VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
    VK_QUERY_TYPE_TIMESTAMP, VK_SHADER_STAGE_COMPUTE_BIT, VK_SUCCESS,
};
use crate::vk_renderer::{FRAMES_IN_FLIGHT, PASS_TIMESTAMP_COUNT};
use crate::vk_rt::VK_BUFFER_USAGE_TRANSFER_SRC_BIT;

/// Creation parameters for [`VulkanModernRasterPipeline`].
#[allow(clippy::wildcard_imports)]
use super::*;

impl VulkanModernRasterPipeline {
    #[allow(clippy::too_many_lines)]
    pub(crate) fn create(
        hw_arc: &Arc<Mutex<VulkanHardwareRuntime>>,
        desc: &ModernRasterInitDesc<'_>,
        base_timeline: u64,
    ) -> Result<Self, RhiError> {
        if desc.width == 0
            || desc.height == 0
            || desc.meshes.is_empty()
            || desc.materials.is_empty()
        {
            return Err(RhiError::InvalidDescriptorSlot);
        }
        let guard = hw_arc.lock().map_err(|_| RhiError::BackendInitFailed)?;

        let mut packed_verts = Vec::new();
        let mut packed_indices: Vec<u32> = Vec::new();
        let mut packed_meshlets: Vec<GpuModernMeshlet> = Vec::new();
        let mut mesh_slices = Vec::with_capacity(desc.meshes.len());
        let mut max_deform_verts = 0usize;
        for (mi, mesh) in desc.meshes.iter().enumerate() {
            let first_vertex = packed_verts.len() as u32;
            let v_cnt = mesh.positions.len();
            let is_def = desc.deformable_flags.get(mi).copied().unwrap_or(false);
            if is_def {
                max_deform_verts = max_deform_verts.max(v_cnt);
            }
            for vi in 0..v_cnt {
                let uv = mesh.uvs.get(vi).copied().unwrap_or([0.0, 0.0]);
                let nrm = mesh.normals.get(vi).copied().unwrap_or([0.0, 1.0, 0.0]);
                packed_verts.push(GpuModernVertex {
                    position: mesh.positions[vi],
                    u: uv[0],
                    normal: nrm,
                    v: uv[1],
                });
            }
            let (first_meshlet, meshlet_count) = build_meshlets_into(
                &mesh.positions,
                &mesh.indices,
                first_vertex,
                is_def,
                &mut packed_indices,
                &mut packed_meshlets,
            );
            mesh_slices.push(ModernMeshSlice {
                first_vertex,
                vertex_count: v_cnt as u32,
                first_meshlet,
                meshlet_count,
                deformable: is_def,
                uvs: mesh.uvs.clone(),
            });
        }
        let interactive_slack = desc.width >= 640 || desc.pbr_atlas_rgba8.is_empty();
        let total_packed_verts = packed_verts.len() as u32;
        let total_packed_indices = packed_indices.len() as u32;
        let total_packed_meshlets = packed_meshlets.len() as u32;
        if packed_verts.is_empty() {
            packed_verts.push(GpuModernVertex {
                position: [0.0; 3],
                u: 0.0,
                normal: [0.0, 1.0, 0.0],
                v: 0.0,
            });
        }
        if packed_indices.is_empty() {
            packed_indices.extend_from_slice(&[0, 0, 0]);
        }
        if packed_meshlets.is_empty() {
            packed_meshlets.push(GpuModernMeshlet {
                bound_sphere: [0.0, 0.0, 0.0, 0.01],
                first_index: 0,
                tri_count: 0,
                is_deformable: 0,
                pad0: 0,
            });
        }

        let verts_bytes = as_pod_bytes(&packed_verts);
        let verts_size = if interactive_slack {
            (verts_bytes.len() as u64 * 2).max(16 * 1024 * 1024)
        } else {
            (verts_bytes.len() as u64 + 131_072).max(131_072)
        };
        let (verts_buf, verts_mem) = guard.create_device_local_buffer(
            verts_size,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            Some(verts_bytes),
            false,
        )?;
        let indices_bytes = as_pod_bytes(&packed_indices);
        let indices_size = if interactive_slack {
            (indices_bytes.len() as u64 * 2).max(16 * 1024 * 1024)
        } else {
            (indices_bytes.len() as u64 + 131_072).max(131_072)
        };
        let (indices_buf, indices_mem) = guard.create_device_local_buffer(
            indices_size,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            Some(indices_bytes),
            false,
        )?;
        let meshlets_bytes = as_pod_bytes(&packed_meshlets);
        let meshlets_size = if interactive_slack {
            (meshlets_bytes.len() as u64 * 2).max(2 * 1024 * 1024)
        } else {
            (meshlets_bytes.len() as u64 + 65_536).max(65_536)
        };
        let (meshlets_buf, meshlets_mem) = guard.create_device_local_buffer(
            meshlets_size,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            Some(meshlets_bytes),
            false,
        )?;

        let mats_bytes = as_pod_bytes(desc.materials);
        let mats_cap = if interactive_slack {
            mats_bytes.len().max(size_of::<GpuMaterial>() * 4_096)
        } else {
            mats_bytes.len().max(size_of::<GpuMaterial>() * 256)
        };

        let pixel_count = u64::from(desc.width) * u64::from(desc.height);
        let half_count = u64::from(desc.width.max(2) >> 1) * u64::from(desc.height.max(2) >> 1);
        let depth_size = (pixel_count * 4).max(16);
        let vis64_size = (pixel_count * 8).max(16);
        let hiz_size = (half_count * 4).max(16);
        let proj_tris_cap = if interactive_slack {
            MAX_MODERN_PROJ_TRIS
        } else {
            32_768
        };
        let proj_tris_size = proj_tris_cap * GPU_PROJECTED_TRI_BYTES;
        let modern_tile_bins_size = modern_tile_bins_byte_size(desc.width, desc.height);
        let tiles_x = u64::from(desc.width.div_ceil(16));
        let tiles_y = u64::from(desc.height.div_ceil(16));
        let ui_bins_size = (tiles_x * tiles_y * 64 * 4).max(256);
        let final_rgba_size = (pixel_count * 4).max(16);

        let dev_rw = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
            | VK_BUFFER_USAGE_TRANSFER_SRC_BIT
            | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        let (depth_buf, depth_mem) =
            guard.create_device_local_buffer(depth_size, dev_rw, None, false)?;
        let (vis64_buf, vis64_mem) =
            guard.create_device_local_buffer(vis64_size, dev_rw, None, false)?;
        let (hiz_buf, hiz_mem) = guard.create_device_local_buffer(hiz_size, dev_rw, None, false)?;
        let (proj_tris_buf, proj_tris_mem) = guard.create_device_local_buffer(
            proj_tris_size,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            None,
            false,
        )?;
        let (modern_tile_bins_buf, modern_tile_bins_mem) = guard.create_device_local_buffer(
            modern_tile_bins_size,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            None,
            false,
        )?;
        let indirect_size = MODERN_INDIRECT_QUEUE_WORDS * 4;
        let (indirect_buf, indirect_mem) = guard.create_device_local_buffer(
            indirect_size,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
                | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT
                | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            None,
            false,
        )?;
        let (ui_bins_buf, ui_bins_mem) = guard.create_device_local_buffer(
            ui_bins_size,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            None,
            false,
        )?;
        let (final_rgba_buf, final_rgba_mem) =
            guard.create_device_local_buffer(final_rgba_size, dev_rw, None, false)?;
        let (scaled_rgba_buf, scaled_rgba_mem) = guard.create_device_local_buffer(
            final_rgba_size,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            None,
            false,
        )?;
        let (readback_stage_buf, readback_stage_mem) =
            guard.create_host_buffer(final_rgba_size, VK_BUFFER_USAGE_TRANSFER_DST_BIT, None)?;

        let (pbr_atlas_img, pbr_atlas_mem, pbr_atlas_view, pbr_atlas_sampler, atlas_mip_levels) =
            if desc.pbr_atlas_rgba8.is_empty() {
                upload_sparse_tiled_rgba8_atlas(
                    &guard,
                    desc.pbr_atlas_w,
                    desc.pbr_atlas_h,
                    desc.pbr_atlas_tile_px.max(16),
                    5,
                    &[],
                )?
            } else {
                upload_mipmapped_rgba8_sampled_atlas(
                    &guard,
                    desc.pbr_atlas_w,
                    desc.pbr_atlas_h,
                    desc.pbr_atlas_tile_px.max(16),
                    desc.pbr_atlas_rgba8,
                )?
            };
        let (ui_atlas_w, ui_atlas_h, ui_atlas_tile_px) = if interactive_slack {
            (8_192, 8_192, 1_024)
        } else {
            (64, 64, 32)
        };
        let (ui_atlas_img, ui_atlas_mem, ui_atlas_view, ui_atlas_sampler, _) =
            upload_sparse_tiled_rgba8_atlas(
                &guard,
                ui_atlas_w,
                ui_atlas_h,
                ui_atlas_tile_px,
                1,
                &[],
            )?;
        let (msdf_atlas_img, msdf_atlas_mem, msdf_atlas_view, msdf_atlas_sampler) =
            upload_rgba8_sampled_atlas(
                &guard,
                desc.msdf_atlas_w,
                desc.msdf_atlas_h,
                desc.msdf_atlas_rgba8,
            )?;

        let modern_bindings = [
            sbo_binding(0),
            sbo_binding(1),
            sbo_binding(2),
            sbo_binding(3),
            sbo_binding(4),
            sbo_binding(5),
            sbo_binding(6),
            VkDescriptorSetLayoutBinding {
                binding: 7,
                descriptor_type: VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                descriptor_count: 1,
                stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
                p_immutable_samplers: null(),
            },
            VkDescriptorSetLayoutBinding {
                binding: 8,
                descriptor_type: VK_DESCRIPTOR_TYPE_SAMPLER,
                descriptor_count: 1,
                stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
                p_immutable_samplers: null(),
            },
            sbo_binding(9),
            sbo_binding(10),
            sbo_binding(11),
            sbo_binding(12),
            sbo_binding(13),
            sbo_binding(14),
            sbo_binding(15),
            sbo_binding(16),
            sbo_binding(17),
        ];

        let ui_bindings = [
            sbo_binding(0),
            sbo_binding(1),
            sbo_binding(2),
            VkDescriptorSetLayoutBinding {
                binding: 3,
                descriptor_type: VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                descriptor_count: 1,
                stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
                p_immutable_samplers: null(),
            },
            VkDescriptorSetLayoutBinding {
                binding: 4,
                descriptor_type: VK_DESCRIPTOR_TYPE_SAMPLER,
                descriptor_count: 1,
                stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
                p_immutable_samplers: null(),
            },
            sbo_binding(5),
            VkDescriptorSetLayoutBinding {
                binding: 6,
                descriptor_type: VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                descriptor_count: 1,
                stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
                p_immutable_samplers: null(),
            },
            sbo_binding(7),
            sbo_binding(8),
            VkDescriptorSetLayoutBinding {
                binding: 9,
                descriptor_type: VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                descriptor_count: 1,
                stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
                p_immutable_samplers: null(),
            },
        ];

        let clear_pso =
            compile_cached_pso(&guard, desc.clear_spirv, desc.clear_entry, &modern_bindings)?;
        let depth_pso =
            compile_cached_pso(&guard, desc.depth_spirv, desc.depth_entry, &modern_bindings)?;
        let vis64_pso =
            compile_cached_pso(&guard, desc.vis64_spirv, desc.vis64_entry, &modern_bindings)?;
        let hiz_pso = compile_cached_pso(&guard, desc.hiz_spirv, desc.hiz_entry, &modern_bindings)?;
        let shade_pso =
            compile_cached_pso(&guard, desc.shade_spirv, desc.shade_entry, &modern_bindings)?;
        let ui_bin_pso =
            compile_cached_pso(&guard, desc.ui_bin_spirv, desc.ui_bin_entry, &ui_bindings)?;
        let ui_pso = compile_cached_pso(&guard, desc.ui_spirv, desc.ui_entry, &ui_bindings)?;
        let fsr_bindings = [sbo_binding(0), sbo_binding(1), sbo_binding(2)];
        let mut fsr_dsl: VkDescriptorSetLayout = 0;
        // SAFETY: Creates 3-SBO descriptor set layout for `csFsrEasuRcasUpscale`.
        unsafe {
            let fsr_dsl_ci = VkDescriptorSetLayoutCreateInfo {
                s_type: STYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                p_next: null(),
                flags: 0,
                binding_count: fsr_bindings.len() as u32,
                p_bindings: fsr_bindings.as_ptr(),
            };
            let _ = (guard.dev_fns.create_descriptor_set_layout)(
                guard.device,
                addr_of!(fsr_dsl_ci),
                null(),
                addr_of_mut!(fsr_dsl),
            );
        }

        let skin_bind_cap = max_deform_verts.max(if interactive_slack { 32_768 } else { 1_024 })
            * size_of::<GpuBindSkinVertex>();
        let skin_bind_upload =
            create_persistent_upload(&guard, skin_bind_cap, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT)?;

        let tile_stage_cap = (desc.pbr_atlas_tile_px.max(16) as usize)
            * (desc.pbr_atlas_tile_px.max(16) as usize)
            * 8;
        let mut ring_slots = Vec::with_capacity(FRAMES_IN_FLIGHT);
        for _ in 0..FRAMES_IN_FLIGHT {
            let mut cmd_pool: VkCommandPool = 0;
            let mut cmd_buf: VkCommandBuffer = 0;
            let mut desc_pool: VkDescriptorPool = 0;
            let modern_set: VkDescriptorSet;
            let ui_set: VkDescriptorSet;
            let fsr_set: VkDescriptorSet;

            let pool_sizes = [
                VkDescriptorPoolSize {
                    ty: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                    descriptor_count: 52,
                },
                VkDescriptorPoolSize {
                    ty: VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                    descriptor_count: 8,
                },
                VkDescriptorPoolSize {
                    ty: VK_DESCRIPTOR_TYPE_SAMPLER,
                    descriptor_count: 6,
                },
            ];
            let dp_ci = VkDescriptorPoolCreateInfo {
                s_type: STYPE_DESCRIPTOR_POOL_CREATE_INFO,
                p_next: null(),
                flags: 0,
                max_sets: 6,
                pool_size_count: pool_sizes.len() as u32,
                p_pool_sizes: pool_sizes.as_ptr(),
            };
            let cp_ci = VkCommandPoolCreateInfo {
                s_type: STYPE_COMMAND_POOL_CREATE_INFO,
                p_next: null(),
                flags: VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
                queue_family_index: guard.queue_family_index,
            };

            let mut query_pool: VkQueryPool = 0;

            // SAFETY: Allocates per-frame command pool, primary command buffer, timestamp pool, descriptor pool, and sets.
            unsafe {
                if guard.capabilities.timestamp_queries {
                    let qp_ci = VkQueryPoolCreateInfo {
                        s_type: STYPE_QUERY_POOL_CREATE_INFO,
                        p_next: null(),
                        flags: 0,
                        query_type: VK_QUERY_TYPE_TIMESTAMP,
                        query_count: PASS_TIMESTAMP_COUNT,
                        pipeline_statistics: 0,
                    };
                    let _ = (guard.dev_fns.create_query_pool)(
                        guard.device,
                        addr_of!(qp_ci),
                        null(),
                        addr_of_mut!(query_pool),
                    );
                }
                if (guard.dev_fns.create_command_pool)(
                    guard.device,
                    addr_of!(cp_ci),
                    null(),
                    addr_of_mut!(cmd_pool),
                ) != VK_SUCCESS
                {
                    return Err(RhiError::BackendInitFailed);
                }
                let cb_ai = VkCommandBufferAllocateInfo {
                    s_type: STYPE_COMMAND_BUFFER_ALLOCATE_INFO,
                    p_next: null(),
                    command_pool: cmd_pool,
                    level: VK_COMMAND_BUFFER_LEVEL_PRIMARY,
                    command_buffer_count: 1,
                };
                if (guard.dev_fns.allocate_command_buffers)(
                    guard.device,
                    addr_of!(cb_ai),
                    addr_of_mut!(cmd_buf),
                ) != VK_SUCCESS
                {
                    return Err(RhiError::BackendInitFailed);
                }
                if (guard.dev_fns.create_descriptor_pool)(
                    guard.device,
                    addr_of!(dp_ci),
                    null(),
                    addr_of_mut!(desc_pool),
                ) != VK_SUCCESS
                {
                    return Err(RhiError::BackendInitFailed);
                }
                let dsls = [shade_pso.dsl, ui_pso.dsl, fsr_dsl];
                let mut sets = [0u64; 3];
                let ds_ai = VkDescriptorSetAllocateInfo {
                    s_type: STYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
                    p_next: null(),
                    descriptor_pool: desc_pool,
                    descriptor_set_count: 3,
                    p_set_layouts: dsls.as_ptr(),
                };
                if (guard.dev_fns.allocate_descriptor_sets)(
                    guard.device,
                    addr_of!(ds_ai),
                    sets.as_mut_ptr(),
                ) != VK_SUCCESS
                {
                    return Err(RhiError::BackendInitFailed);
                }
                modern_set = sets[0];
                ui_set = sets[1];
                fsr_set = sets[2];
            }

            let deform_cap_verts =
                max_deform_verts.max(if interactive_slack { 16_384 } else { 1_024 });
            let deform_vtx_upload = Some(create_persistent_upload(
                &guard,
                deform_cap_verts * size_of::<GpuModernVertex>(),
                VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            )?);
            let slot_mats_upload =
                create_persistent_upload(&guard, mats_cap, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT)?;
            slot_mats_upload.write_bytes(mats_bytes);
            let init_overlay_cap = MAX_MODERN_OVERLAY_BYTES
                .max(32usize.saturating_add((desc.width as usize) * (desc.height as usize) * 4));
            let mut image_available_sem: VkSemaphore = 0;
            // SAFETY: Creates per-slot binary acquire semaphore for GPU-side swapchain wait.
            unsafe {
                let sem_ci = VkSemaphoreCreateInfo {
                    s_type: STYPE_SEMAPHORE_CREATE_INFO,
                    p_next: null(),
                    flags: 0,
                };
                if (guard.dev_fns.create_semaphore)(
                    guard.device,
                    addr_of!(sem_ci),
                    null(),
                    addr_of_mut!(image_available_sem),
                ) != VK_SUCCESS
                {
                    return Err(RhiError::BackendInitFailed);
                }
            }

            ring_slots.push(ModernRingSlot {
                cmd_pool,
                cmd_buf,
                desc_pool,
                modern_set,
                ui_set,
                skin_set: 0,
                fsr_set,
                uni_upload: create_persistent_upload(
                    &guard,
                    size_of::<ModernGpuUniforms>(),
                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                )?,
                jobs_upload: create_persistent_upload(
                    &guard,
                    (if interactive_slack {
                        MAX_MODERN_MESHLET_JOBS
                    } else {
                        4_096
                    }) * size_of::<[u32; 2]>(),
                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                )?,
                inst_upload: create_persistent_upload(
                    &guard,
                    MAX_MODERN_INSTANCES * size_of::<GpuModernInstance>(),
                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                )?,
                mats_upload: slot_mats_upload,
                mats_synced_gen: 1,
                lights_upload: create_persistent_upload(
                    &guard,
                    MAX_MODERN_LIGHTS * size_of::<GpuPunctualLight>(),
                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                )?,
                stamps_upload: create_persistent_upload(
                    &guard,
                    MAX_MODERN_STAMPS * size_of::<GpuPhysicsSurfaceStamp>(),
                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                )?,
                ui_u_upload: create_persistent_upload(
                    &guard,
                    64,
                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                )?,
                fsr_uni_upload: create_persistent_upload(
                    &guard,
                    32,
                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                )?,
                ui_q_upload: create_persistent_upload(
                    &guard,
                    MAX_MODERN_UI_QUADS * 64,
                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                )?,
                ui_g_upload: create_persistent_upload(
                    &guard,
                    MAX_MODERN_UI_GLYPHS * 48,
                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                )?,
                overlay_upload: create_persistent_upload(
                    &guard,
                    init_overlay_cap,
                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                )?,
                tile_upload: create_persistent_upload(
                    &guard,
                    tile_stage_cap,
                    VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                )?,
                skin_jobs_upload: create_persistent_upload(
                    &guard,
                    64 * size_of::<GpuModernSkinBatchJob>(),
                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                )?,
                skin_bones_upload: create_persistent_upload(
                    &guard,
                    1_024 * 64,
                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                )?,
                deform_vtx_upload,
                retired_stream_buffers: Vec::new(),
                image_available_sem,
                query_pool,
                query_ready: false,
                in_flight_timeline: 0,
            });
        }
        drop(guard);

        let pipe = Self {
            hw: Arc::clone(hw_arc),
            width: desc.width,
            height: desc.height,
            atlas_w: desc.pbr_atlas_w,
            atlas_h: desc.pbr_atlas_h,
            atlas_tile_px: desc.pbr_atlas_tile_px.max(16),
            atlas_mip_levels,
            ui_atlas_w,
            ui_atlas_h,
            ui_atlas_tile_px,
            total_packed_verts,
            total_packed_indices,
            total_packed_meshlets,
            mesh_slices,
            pending_deform_updates: Vec::new(),
            queued_mesh_streams: Vec::new(),
            queued_tile_updates: Vec::new(),
            queued_ui_tile_updates: Vec::new(),
            meshlet_jobs_scratch: Vec::with_capacity(512),
            gpu_instances_scratch: Vec::with_capacity(256),
            last_instance_custom_ids: Vec::with_capacity(256),
            verts_buf,
            verts_mem,
            verts_size,
            indices_buf,
            indices_mem,
            indices_size,
            meshlets_buf,
            meshlets_mem,
            meshlets_size,
            mats_size: mats_cap as u64,
            cached_materials: desc.materials.to_vec(),
            materials_generation: 1,
            depth_buf,
            depth_mem,
            depth_size,
            vis64_buf,
            vis64_mem,
            vis64_size,
            hiz_buf,
            hiz_mem,
            hiz_size,
            proj_tris_buf,
            proj_tris_mem,
            proj_tris_size,
            modern_tile_bins_buf,
            modern_tile_bins_mem,
            modern_tile_bins_size,
            indirect_buf,
            indirect_mem,
            indirect_size,
            ui_bins_buf,
            ui_bins_mem,
            ui_bins_size,
            final_rgba_buf,
            final_rgba_mem,
            final_rgba_size,
            scaled_rgba_buf,
            scaled_rgba_mem,
            readback_stage_buf,
            readback_stage_mem,
            pbr_atlas_img,
            pbr_atlas_mem,
            pbr_atlas_view,
            pbr_atlas_sampler,
            ui_atlas_img,
            ui_atlas_mem,
            ui_atlas_view,
            ui_atlas_sampler,
            msdf_atlas_img,
            msdf_atlas_mem,
            msdf_atlas_view,
            msdf_atlas_sampler,
            clear_pso,
            depth_pso,
            vis64_pso,
            hiz_pso,
            shade_pso,
            ui_bin_pso,
            ui_pso,
            two_phase_psos: None,
            skin_pso: None,
            gpu_vfx_pool: None,
            decal_fog_vsm: None,
            fsr_dsl,
            fsr_pso: None,
            render_scale: 1.0,
            prev_applied_scale: 1.0,
            fsr_sharpness: 0.25,
            skin_bind_upload,
            skin_bind_cursor: 0,
            mesh_skin_ranges: std::collections::BTreeMap::new(),
            queued_skin_jobs: Vec::new(),
            skin_jobs_scratch: Vec::with_capacity(16),
            skin_bones_scratch: Vec::with_capacity(256),
            gpu_skin_dispatches_executed: 0,
            indirect_dispatches_executed: 0,
            prev_cam_eye_fov: [0.0; 4],
            prev_cam_fwd_aspect: [0.0, 0.0, -1.0, 1.0],
            prev_cam_right_pad: [1.0, 0.0, 0.0, 0.0],
            prev_cam_up_pad: [0.0, 1.0, 0.0, 0.0],
            prev_hiz_ready: false,
            ring_slots,
            frames_rendered: 0,
            mesh_streams_executed: 0,
            resizes_executed: 0,
            last_submitted_timeline: 0,
            timeline_seq: base_timeline,
            last_gpu_timings: GpuFrameTimings {
                modern_tier_active: true,
                ..GpuFrameTimings::default()
            },
        };
        pipe.write_all_ring_descriptors()?;
        Ok(pipe)
    }

    #[allow(clippy::too_many_lines)]
    pub(super) fn write_all_ring_descriptors(&self) -> Result<(), RhiError> {
        let guard = self.hw.lock().map_err(|_| RhiError::BackendInitFailed)?;
        let pbr_img_info = VkDescriptorImageInfo {
            sampler: 0,
            image_view: self.pbr_atlas_view,
            image_layout: VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        };
        let pbr_samp_info = VkDescriptorImageInfo {
            sampler: self.pbr_atlas_sampler,
            image_view: 0,
            image_layout: 0,
        };
        let msdf_img_info = VkDescriptorImageInfo {
            sampler: 0,
            image_view: self.msdf_atlas_view,
            image_layout: VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        };
        let msdf_samp_info = VkDescriptorImageInfo {
            sampler: self.msdf_atlas_sampler,
            image_view: 0,
            image_layout: 0,
        };
        let ui_hi_img_info = VkDescriptorImageInfo {
            sampler: 0,
            image_view: self.ui_atlas_view,
            image_layout: VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        };

        for slot in &self.ring_slots {
            let m_bufs = [
                VkDescriptorBufferInfo {
                    buffer: slot.uni_upload.buf,
                    offset: 0,
                    range: slot.uni_upload.cap_bytes as u64,
                },
                VkDescriptorBufferInfo {
                    buffer: self.verts_buf,
                    offset: 0,
                    range: self.verts_size,
                },
                VkDescriptorBufferInfo {
                    buffer: slot.jobs_upload.buf,
                    offset: 0,
                    range: slot.jobs_upload.cap_bytes as u64,
                },
                VkDescriptorBufferInfo {
                    buffer: slot.inst_upload.buf,
                    offset: 0,
                    range: slot.inst_upload.cap_bytes as u64,
                },
                VkDescriptorBufferInfo {
                    buffer: slot.mats_upload.buf,
                    offset: 0,
                    range: slot.mats_upload.cap_bytes as u64,
                },
                VkDescriptorBufferInfo {
                    buffer: slot.lights_upload.buf,
                    offset: 0,
                    range: slot.lights_upload.cap_bytes as u64,
                },
                VkDescriptorBufferInfo {
                    buffer: slot.stamps_upload.buf,
                    offset: 0,
                    range: slot.stamps_upload.cap_bytes as u64,
                },
                VkDescriptorBufferInfo {
                    buffer: self.depth_buf,
                    offset: 0,
                    range: self.depth_size,
                },
                VkDescriptorBufferInfo {
                    buffer: self.vis64_buf,
                    offset: 0,
                    range: self.vis64_size,
                },
                VkDescriptorBufferInfo {
                    buffer: self.hiz_buf,
                    offset: 0,
                    range: self.hiz_size,
                },
                VkDescriptorBufferInfo {
                    buffer: self.final_rgba_buf,
                    offset: 0,
                    range: self.final_rgba_size,
                },
                VkDescriptorBufferInfo {
                    buffer: self.proj_tris_buf,
                    offset: 0,
                    range: self.proj_tris_size,
                },
                VkDescriptorBufferInfo {
                    buffer: self.modern_tile_bins_buf,
                    offset: 0,
                    range: self.modern_tile_bins_size,
                },
                VkDescriptorBufferInfo {
                    buffer: self.indices_buf,
                    offset: 0,
                    range: self.indices_size,
                },
                VkDescriptorBufferInfo {
                    buffer: self.meshlets_buf,
                    offset: 0,
                    range: self.meshlets_size,
                },
                VkDescriptorBufferInfo {
                    buffer: self.indirect_buf,
                    offset: 0,
                    range: self.indirect_size,
                },
            ];

            let sbo_bindings_idx = [0u32, 1, 2, 3, 4, 5, 6, 9, 10, 11, 12, 13, 14, 15, 16, 17];
            let mut writes = Vec::with_capacity(32);
            for (bi, &binding) in sbo_bindings_idx.iter().enumerate() {
                writes.push(VkWriteDescriptorSet {
                    s_type: STYPE_WRITE_DESCRIPTOR_SET,
                    p_next: null(),
                    dst_set: slot.modern_set,
                    dst_binding: binding,
                    dst_array_element: 0,
                    descriptor_count: 1,
                    descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                    p_image_info: null(),
                    p_buffer_info: addr_of!(m_bufs[bi]),
                    p_texel_buffer_view: null(),
                });
            }
            writes.push(VkWriteDescriptorSet {
                s_type: STYPE_WRITE_DESCRIPTOR_SET,
                p_next: null(),
                dst_set: slot.modern_set,
                dst_binding: 7,
                dst_array_element: 0,
                descriptor_count: 1,
                descriptor_type: VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                p_image_info: addr_of!(pbr_img_info).cast::<c_void>(),
                p_buffer_info: null(),
                p_texel_buffer_view: null(),
            });
            writes.push(VkWriteDescriptorSet {
                s_type: STYPE_WRITE_DESCRIPTOR_SET,
                p_next: null(),
                dst_set: slot.modern_set,
                dst_binding: 8,
                dst_array_element: 0,
                descriptor_count: 1,
                descriptor_type: VK_DESCRIPTOR_TYPE_SAMPLER,
                p_image_info: addr_of!(pbr_samp_info).cast::<c_void>(),
                p_buffer_info: null(),
                p_texel_buffer_view: null(),
            });

            let ui_bufs = [
                VkDescriptorBufferInfo {
                    buffer: slot.ui_u_upload.buf,
                    offset: 0,
                    range: slot.ui_u_upload.cap_bytes as u64,
                },
                VkDescriptorBufferInfo {
                    buffer: slot.ui_q_upload.buf,
                    offset: 0,
                    range: slot.ui_q_upload.cap_bytes as u64,
                },
                VkDescriptorBufferInfo {
                    buffer: slot.ui_g_upload.buf,
                    offset: 0,
                    range: slot.ui_g_upload.cap_bytes as u64,
                },
                VkDescriptorBufferInfo {
                    buffer: self.final_rgba_buf,
                    offset: 0,
                    range: self.final_rgba_size,
                },
                VkDescriptorBufferInfo {
                    buffer: self.ui_bins_buf,
                    offset: 0,
                    range: self.ui_bins_size,
                },
                VkDescriptorBufferInfo {
                    buffer: slot.overlay_upload.buf,
                    offset: 0,
                    range: slot.overlay_upload.cap_bytes as u64,
                },
            ];
            let ui_sbo_bindings = [0u32, 1, 2, 5, 7, 8];
            for (bi, &binding) in ui_sbo_bindings.iter().enumerate() {
                writes.push(VkWriteDescriptorSet {
                    s_type: STYPE_WRITE_DESCRIPTOR_SET,
                    p_next: null(),
                    dst_set: slot.ui_set,
                    dst_binding: binding,
                    dst_array_element: 0,
                    descriptor_count: 1,
                    descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                    p_image_info: null(),
                    p_buffer_info: addr_of!(ui_bufs[bi]),
                    p_texel_buffer_view: null(),
                });
            }
            writes.push(VkWriteDescriptorSet {
                s_type: STYPE_WRITE_DESCRIPTOR_SET,
                p_next: null(),
                dst_set: slot.ui_set,
                dst_binding: 3,
                dst_array_element: 0,
                descriptor_count: 1,
                descriptor_type: VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                p_image_info: addr_of!(msdf_img_info).cast::<c_void>(),
                p_buffer_info: null(),
                p_texel_buffer_view: null(),
            });
            writes.push(VkWriteDescriptorSet {
                s_type: STYPE_WRITE_DESCRIPTOR_SET,
                p_next: null(),
                dst_set: slot.ui_set,
                dst_binding: 4,
                dst_array_element: 0,
                descriptor_count: 1,
                descriptor_type: VK_DESCRIPTOR_TYPE_SAMPLER,
                p_image_info: addr_of!(msdf_samp_info).cast::<c_void>(),
                p_buffer_info: null(),
                p_texel_buffer_view: null(),
            });
            writes.push(VkWriteDescriptorSet {
                s_type: STYPE_WRITE_DESCRIPTOR_SET,
                p_next: null(),
                dst_set: slot.ui_set,
                dst_binding: 6,
                dst_array_element: 0,
                descriptor_count: 1,
                descriptor_type: VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                p_image_info: addr_of!(pbr_img_info).cast::<c_void>(),
                p_buffer_info: null(),
                p_texel_buffer_view: null(),
            });
            writes.push(VkWriteDescriptorSet {
                s_type: STYPE_WRITE_DESCRIPTOR_SET,
                p_next: null(),
                dst_set: slot.ui_set,
                dst_binding: 9,
                dst_array_element: 0,
                descriptor_count: 1,
                descriptor_type: VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                p_image_info: addr_of!(ui_hi_img_info).cast::<c_void>(),
                p_buffer_info: null(),
                p_texel_buffer_view: null(),
            });

            let fsr_bufs = [
                VkDescriptorBufferInfo {
                    buffer: slot.fsr_uni_upload.buf,
                    offset: 0,
                    range: 32,
                },
                VkDescriptorBufferInfo {
                    buffer: self.scaled_rgba_buf,
                    offset: 0,
                    range: self.final_rgba_size,
                },
                VkDescriptorBufferInfo {
                    buffer: self.final_rgba_buf,
                    offset: 0,
                    range: self.final_rgba_size,
                },
            ];
            for (bi, buf_info) in fsr_bufs.iter().enumerate() {
                writes.push(VkWriteDescriptorSet {
                    s_type: STYPE_WRITE_DESCRIPTOR_SET,
                    p_next: null(),
                    dst_set: slot.fsr_set,
                    dst_binding: bi as u32,
                    dst_array_element: 0,
                    descriptor_count: 1,
                    descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                    p_image_info: null(),
                    p_buffer_info: addr_of!(*buf_info),
                    p_texel_buffer_view: null(),
                });
            }

            // SAFETY: All buffer and image infos outlive the synchronous `vkUpdateDescriptorSets` call.
            unsafe {
                (guard.dev_fns.update_descriptor_sets)(
                    guard.device,
                    writes.len() as u32,
                    writes.as_ptr(),
                    0,
                    null(),
                );
            }
        }
        Ok(())
    }

    #[must_use]
    pub const fn extent(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    #[must_use]
    pub const fn frames_rendered(&self) -> u64 {
        self.frames_rendered
    }

    #[must_use]
    pub const fn resizes_executed(&self) -> u64 {
        self.resizes_executed
    }

    #[must_use]
    pub const fn mesh_streams_executed(&self) -> u64 {
        self.mesh_streams_executed
    }
}

impl Drop for VulkanModernRasterPipeline {
    #[allow(clippy::too_many_lines)]
    fn drop(&mut self) {
        let Ok(guard) = self.hw.lock() else {
            return;
        };
        // SAFETY: Synchronizes GPU once at teardown and frees all ring slots, PSOs, atlases, and VRAM buffers.
        unsafe {
            let _ = (guard.dev_fns.device_wait_idle)(guard.device);
            for slot in &self.ring_slots {
                for up in [
                    Some(&slot.uni_upload),
                    Some(&slot.jobs_upload),
                    Some(&slot.inst_upload),
                    Some(&slot.mats_upload),
                    Some(&slot.lights_upload),
                    Some(&slot.stamps_upload),
                    Some(&slot.ui_u_upload),
                    Some(&slot.fsr_uni_upload),
                    Some(&slot.ui_q_upload),
                    Some(&slot.ui_g_upload),
                    Some(&slot.overlay_upload),
                    Some(&slot.tile_upload),
                    Some(&slot.skin_jobs_upload),
                    Some(&slot.skin_bones_upload),
                    slot.deform_vtx_upload.as_ref(),
                ]
                .into_iter()
                .flatten()
                {
                    if up.mapped_addr != 0 {
                        (guard.dev_fns.unmap_memory)(guard.device, up.mem);
                    }
                    (guard.dev_fns.destroy_buffer)(guard.device, up.buf, null());
                    (guard.dev_fns.free_memory)(guard.device, up.mem, null());
                }
                if slot.image_available_sem != 0 {
                    (guard.dev_fns.destroy_semaphore)(
                        guard.device,
                        slot.image_available_sem,
                        null(),
                    );
                }
                if slot.desc_pool != 0 {
                    (guard.dev_fns.destroy_descriptor_pool)(guard.device, slot.desc_pool, null());
                }
                if slot.query_pool != 0 {
                    (guard.dev_fns.destroy_query_pool)(guard.device, slot.query_pool, null());
                }
                if slot.cmd_pool != 0 {
                    (guard.dev_fns.destroy_command_pool)(guard.device, slot.cmd_pool, null());
                }
                for &(rb, rm) in &slot.retired_stream_buffers {
                    if rb != 0 {
                        (guard.dev_fns.destroy_buffer)(guard.device, rb, null());
                    }
                    if rm != 0 {
                        (guard.dev_fns.free_memory)(guard.device, rm, null());
                    }
                }
            }
            for ms in &self.queued_mesh_streams {
                if ms.stage_buf != 0 {
                    (guard.dev_fns.destroy_buffer)(guard.device, ms.stage_buf, null());
                }
                if ms.stage_mem != 0 {
                    (guard.dev_fns.free_memory)(guard.device, ms.stage_mem, null());
                }
            }
            {
                let up = &self.skin_bind_upload;
                if up.mapped_addr != 0 {
                    (guard.dev_fns.unmap_memory)(guard.device, up.mem);
                }
                (guard.dev_fns.destroy_buffer)(guard.device, up.buf, null());
                (guard.dev_fns.free_memory)(guard.device, up.mem, null());
            }

            if self.fsr_dsl != 0 {
                (guard.dev_fns.destroy_descriptor_set_layout)(guard.device, self.fsr_dsl, null());
            }

            if let Some(ref mut vfx) = self.gpu_vfx_pool {
                vfx.destroy(&guard);
            }
            if let Some(ref mut dfv) = self.decal_fog_vsm {
                dfv.destroy(&guard);
            }
            if let Some(ref tp) = self.two_phase_psos {
                for pso in tp {
                    if pso.pipeline != 0 {
                        (guard.dev_fns.destroy_pipeline)(guard.device, pso.pipeline, null());
                    }
                    if pso.pipe_layout != 0 {
                        (guard.dev_fns.destroy_pipeline_layout)(
                            guard.device,
                            pso.pipe_layout,
                            null(),
                        );
                    }
                    if pso.dsl != 0 {
                        (guard.dev_fns.destroy_descriptor_set_layout)(
                            guard.device,
                            pso.dsl,
                            null(),
                        );
                    }
                    if pso.shader_mod != 0 {
                        (guard.dev_fns.destroy_shader_module)(guard.device, pso.shader_mod, null());
                    }
                }
            }
            for opt_pso in [self.skin_pso.as_ref(), self.fsr_pso.as_ref()]
                .into_iter()
                .flatten()
            {
                if opt_pso.pipeline != 0 {
                    (guard.dev_fns.destroy_pipeline)(guard.device, opt_pso.pipeline, null());
                }
                if opt_pso.pipe_layout != 0 {
                    (guard.dev_fns.destroy_pipeline_layout)(
                        guard.device,
                        opt_pso.pipe_layout,
                        null(),
                    );
                }
                if opt_pso.dsl != 0 {
                    (guard.dev_fns.destroy_descriptor_set_layout)(
                        guard.device,
                        opt_pso.dsl,
                        null(),
                    );
                }
                if opt_pso.shader_mod != 0 {
                    (guard.dev_fns.destroy_shader_module)(guard.device, opt_pso.shader_mod, null());
                }
            }

            for pso in [
                &self.clear_pso,
                &self.depth_pso,
                &self.vis64_pso,
                &self.hiz_pso,
                &self.shade_pso,
                &self.ui_bin_pso,
                &self.ui_pso,
            ] {
                if pso.pipeline != 0 {
                    (guard.dev_fns.destroy_pipeline)(guard.device, pso.pipeline, null());
                }
                if pso.pipe_layout != 0 {
                    (guard.dev_fns.destroy_pipeline_layout)(guard.device, pso.pipe_layout, null());
                }
                if pso.dsl != 0 {
                    (guard.dev_fns.destroy_descriptor_set_layout)(guard.device, pso.dsl, null());
                }
                if pso.shader_mod != 0 {
                    (guard.dev_fns.destroy_shader_module)(guard.device, pso.shader_mod, null());
                }
            }

            for (samp, view, img, mem) in [
                (
                    self.pbr_atlas_sampler,
                    self.pbr_atlas_view,
                    self.pbr_atlas_img,
                    self.pbr_atlas_mem,
                ),
                (
                    self.ui_atlas_sampler,
                    self.ui_atlas_view,
                    self.ui_atlas_img,
                    self.ui_atlas_mem,
                ),
                (
                    self.msdf_atlas_sampler,
                    self.msdf_atlas_view,
                    self.msdf_atlas_img,
                    self.msdf_atlas_mem,
                ),
            ] {
                if samp != 0 {
                    (guard.dev_fns.destroy_sampler)(guard.device, samp, null());
                }
                if view != 0 {
                    (guard.dev_fns.destroy_image_view)(guard.device, view, null());
                }
                if img != 0 {
                    (guard.dev_fns.destroy_image)(guard.device, img, null());
                }
                if mem != 0 {
                    (guard.dev_fns.free_memory)(guard.device, mem, null());
                }
            }

            for (buf, mem) in [
                (self.verts_buf, self.verts_mem),
                (self.indices_buf, self.indices_mem),
                (self.meshlets_buf, self.meshlets_mem),
                (self.depth_buf, self.depth_mem),
                (self.vis64_buf, self.vis64_mem),
                (self.hiz_buf, self.hiz_mem),
                (self.proj_tris_buf, self.proj_tris_mem),
                (self.modern_tile_bins_buf, self.modern_tile_bins_mem),
                (self.indirect_buf, self.indirect_mem),
                (self.ui_bins_buf, self.ui_bins_mem),
                (self.final_rgba_buf, self.final_rgba_mem),
                (self.scaled_rgba_buf, self.scaled_rgba_mem),
                (self.readback_stage_buf, self.readback_stage_mem),
            ] {
                if buf != 0 {
                    (guard.dev_fns.destroy_buffer)(guard.device, buf, null());
                }
                if mem != 0 {
                    (guard.dev_fns.free_memory)(guard.device, mem, null());
                }
            }
        }
    }
}
