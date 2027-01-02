use std::collections::BTreeMap;
use std::ffi::c_void;
use std::mem::size_of;
use std::ptr::{addr_of, addr_of_mut, null, null_mut};
use std::sync::{Arc, Mutex};

use monorok_rhi::{
    GpuFrameTimings, GpuFrameUniforms, GpuMaterial, GpuPhysicsSurfaceStamp, GpuPunctualLight,
    RhiError,
};

use crate::vk_common::{
    compile_cached_pso, create_sparse_rgba8_2d_array, prepare_unbuilt_persistent_blas_ex,
    upload_mipmapped_rgba8_sampled_atlas, upload_rgba8_sampled_atlas,
    upload_sparse_tiled_rgba8_atlas, PersistentBlasEntry, UnbuiltBlasBuildDesc,
};
use crate::vk_hal::imp::{
    VkCommandBuffer, VkCommandBufferAllocateInfo, VkCommandBufferBeginInfo, VkCommandPool,
    VkCommandPoolCreateInfo, VkDescriptorImageInfo, VkDescriptorPool, VkDescriptorPoolCreateInfo,
    VkDescriptorPoolSize, VkDescriptorSetAllocateInfo, VkDescriptorSetLayout,
    VkDescriptorSetLayoutBinding, VkDescriptorSetLayoutCreateInfo, VkQueryPool,
    VkQueryPoolCreateInfo, VkSemaphore, VkSemaphoreCreateInfo, VkSubmitInfo, VkWriteDescriptorSet,
    VulkanHardwareRuntime, STYPE_COMMAND_BUFFER_ALLOCATE_INFO, STYPE_COMMAND_BUFFER_BEGIN_INFO,
    STYPE_COMMAND_POOL_CREATE_INFO, STYPE_DESCRIPTOR_POOL_CREATE_INFO,
    STYPE_DESCRIPTOR_SET_ALLOCATE_INFO, STYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
    STYPE_QUERY_POOL_CREATE_INFO, STYPE_SEMAPHORE_CREATE_INFO, STYPE_SUBMIT_INFO,
    STYPE_WRITE_DESCRIPTOR_SET, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
    VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_COMMAND_BUFFER_LEVEL_PRIMARY,
    VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
    VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, VK_DESCRIPTOR_TYPE_SAMPLER,
    VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
    VK_QUERY_TYPE_TIMESTAMP, VK_SHADER_STAGE_COMPUTE_BIT, VK_SUCCESS,
};
use crate::vk_rt::{
    VkAccelerationStructureKHR, VkAsBuildGeometryInfoKHR, VkAsBuildRangeInfoKHR,
    VkAsBuildSizesInfoKHR, VkAsCreateInfoKHR, VkAsGeometryDataKHR, VkAsGeometryInstancesDataKHR,
    VkAsGeometryKHR, VkAsGeometryTrianglesDataKHR, VkAsInstanceKHR,
    STYPE_AS_BUILD_GEOMETRY_INFO_KHR, STYPE_AS_BUILD_SIZES_INFO_KHR, STYPE_AS_CREATE_INFO_KHR,
    STYPE_AS_GEOMETRY_INSTANCES_DATA_KHR, STYPE_AS_GEOMETRY_KHR,
    STYPE_AS_GEOMETRY_TRIANGLES_DATA_KHR, VK_AS_BUILD_TYPE_DEVICE_KHR, VK_AS_TYPE_BOTTOM_LEVEL_KHR,
    VK_AS_TYPE_TOP_LEVEL_KHR, VK_BUFFER_USAGE_AS_BUILD_INPUT_READ_ONLY_BIT_KHR,
    VK_BUFFER_USAGE_AS_STORAGE_BIT_KHR, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
    VK_BUILD_AS_ALLOW_UPDATE_BIT_KHR, VK_BUILD_AS_MODE_BUILD_KHR,
    VK_BUILD_AS_PREFER_FAST_BUILD_BIT_KHR, VK_BUILD_AS_PREFER_FAST_TRACE_BIT_KHR,
    VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, VK_FORMAT_R32G32B32_SFLOAT,
    VK_GEOMETRY_OPAQUE_BIT_KHR, VK_GEOMETRY_TYPE_INSTANCES_KHR, VK_GEOMETRY_TYPE_TRIANGLES_KHR,
    VK_INDEX_TYPE_UINT32,
};

use super::types::{
    alloc_persistent_upload, create_present_blit_image, is_caustic_material, sbo_binding,
    FrameInFlightSlot, GpuSkinBatchJob, RendererInstance, RendererVertex, CAUSTIC_GRID_UINT_COUNT,
    CLUSTERED_LIGHT_GRID_BYTES, CLUSTERED_LIGHT_GRID_UINTS, MAX_RING_INSTANCES, MAX_RING_LIGHTS,
    MAX_RING_OVERLAY_BYTES, MAX_RING_STAMPS, MAX_RING_UI_GLYPHS, MAX_RING_UI_QUADS,
    MAX_SKIN_BONES_PER_FRAME, MAX_SKIN_JOBS_PER_FRAME, PASS_TIMESTAMP_COUNT, SHARC_CACHE_CELLS,
    SKY_LUT_BYTES,
};
use super::{
    RendererInitDesc, VulkanRenderer, FRAMES_IN_FLIGHT, HIRES_3D_INTERACTIVE_LAYERS,
    MAX_BINDLESS_3D_TEXTURES,
};

impl VulkanRenderer {
    #[allow(clippy::too_many_lines)]
    pub(crate) fn create(
        hw: Arc<Mutex<VulkanHardwareRuntime>>,
        desc: &RendererInitDesc<'_>,
    ) -> Result<Self, RhiError> {
        let pixel_count = desc.width.saturating_mul(desc.height);
        if pixel_count == 0 || desc.meshes.is_empty() || desc.materials.is_empty() {
            return Err(RhiError::InvalidDescriptorSlot);
        }

        let guard = hw.lock().map_err(|_| RhiError::BackendInitFailed)?;
        let rt = guard.load_rt_fns().ok_or(RhiError::BackendInitFailed)?;

        let mut packed_vertices: Vec<RendererVertex> = Vec::new();
        let mut packed_triangles: Vec<[u32; 4]> = Vec::new();
        let mut blas_entries: Vec<PersistentBlasEntry> = Vec::with_capacity(desc.meshes.len());
        let mut blas_opaque_flags = Vec::with_capacity(desc.meshes.len());
        let mut blas_deform_offsets = Vec::with_capacity(desc.meshes.len());
        let mut deform_pos_total_bytes = 0usize;
        let mut deform_ssbo_total_bytes = 0usize;
        let mut max_deform_scratch = 0u64;
        let mut sum_deform_scratch = 0u64;

        let mut pending_blas_batch: Vec<UnbuiltBlasBuildDesc> =
            Vec::with_capacity(desc.meshes.len());

        for (mi, mesh) in desc.meshes.iter().enumerate() {
            let first_vtx = packed_vertices.len() as u32;
            let first_tri = packed_triangles.len() as u32;
            for (vi, &pos) in mesh.positions.iter().enumerate() {
                let nrm = mesh.normals.get(vi).copied().unwrap_or([0.0, 1.0, 0.0]);
                let uv = mesh.uvs.get(vi).copied().unwrap_or([0.0, 0.0]);
                packed_vertices.push(RendererVertex {
                    position: pos,
                    u: uv[0],
                    normal: nrm,
                    v: uv[1],
                    prev_position: pos,
                    packed_color: 0,
                });
            }
            for tri in mesh.indices.chunks_exact(3) {
                packed_triangles.push([
                    first_vtx + tri[0],
                    first_vtx + tri[1],
                    first_vtx + tri[2],
                    0,
                ]);
            }
            let deformable = desc.deformable_flags.get(mi).copied().unwrap_or(false);
            let opaque = desc.opaque_flags.get(mi).copied().unwrap_or(true);
            let (entry, build_desc) = match prepare_unbuilt_persistent_blas_ex(
                &guard, &rt, mesh, deformable, opaque, first_vtx, first_tri,
            ) {
                Ok(pair) => pair,
                Err(err) => {
                    // SAFETY: Releases all previously created BLAS handles/buffers on partial-init error.
                    unsafe {
                        for b in &blas_entries {
                            (rt.destroy_as)(guard.device, b.blas, null());
                            for (buf, alloc) in [
                                (b.blas_buf, b.blas_alloc),
                                (b.vtx_buf, b.vtx_alloc),
                                (b.idx_buf, b.idx_alloc),
                            ] {
                                (guard.dev_fns.destroy_buffer)(guard.device, buf, null());
                                guard.free_pooled_memory(alloc);
                            }
                        }
                    }
                    return Err(err);
                }
            };
            pending_blas_batch.push(build_desc);
            if deformable {
                blas_deform_offsets.push((deform_pos_total_bytes, deform_ssbo_total_bytes));
                deform_pos_total_bytes += mesh.positions.len() * 12;
                deform_ssbo_total_bytes += mesh.positions.len() * size_of::<RendererVertex>();
                let req_scratch = entry.build_scratch_size.max(entry.update_scratch_size);
                max_deform_scratch = max_deform_scratch.max(req_scratch);
                sum_deform_scratch += (req_scratch.max(256) + 255) & !255;
            } else {
                blas_deform_offsets.push((0, 0));
            }
            blas_entries.push(entry);
            blas_opaque_flags.push(opaque);
        }

        // Batch all initial BLAS builds through ONE shared ring scratch buffer instead of
        // allocating a separate `VkDeviceMemory` scratch buffer per mesh.
        if !pending_blas_batch.is_empty() {
            let max_single_scratch = pending_blas_batch
                .iter()
                .map(|b| (b.build_scratch_size.max(256) + 255) & !255)
                .max()
                .unwrap_or(256);
            let sum_all_scratch: u64 = pending_blas_batch
                .iter()
                .map(|b| (b.build_scratch_size.max(256) + 255) & !255)
                .sum();
            let ring_scratch_cap = sum_all_scratch
                .min(16 * 1024 * 1024)
                .max(max_single_scratch);
            let (ring_scr_buf, ring_scr_mem, ring_scr_raw) = guard.create_bda_buffer(
                &rt,
                ring_scratch_cap + 256,
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                None,
            )?;
            let ring_scr_addr = (ring_scr_raw + 255) & !255;

            let mut cursor = 0usize;
            while cursor < pending_blas_batch.len() {
                let mut used_scratch = 0u64;
                let mut chunk_end = cursor;
                while chunk_end < pending_blas_batch.len() && (chunk_end - cursor) < 128 {
                    let req =
                        (pending_blas_batch[chunk_end].build_scratch_size.max(256) + 255) & !255;
                    if chunk_end > cursor && used_scratch + req > ring_scratch_cap {
                        break;
                    }
                    used_scratch += req;
                    chunk_end += 1;
                }
                let slice = &pending_blas_batch[cursor..chunk_end];
                // SAFETY: Submits one batched `vkCmdBuildAccelerationStructuresKHR` using disjoint
                // 256B-aligned slices of the single shared ring scratch buffer.
                unsafe {
                    let _ = (guard.dev_fns.reset_command_pool)(guard.device, guard.command_pool, 0);
                    let begin = VkCommandBufferBeginInfo {
                        s_type: STYPE_COMMAND_BUFFER_BEGIN_INFO,
                        p_next: null(),
                        flags: VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
                        p_inheritance_info: null(),
                    };
                    let _ =
                        (guard.dev_fns.begin_command_buffer)(guard.command_buffer, addr_of!(begin));
                    let mut geoms = Vec::with_capacity(slice.len());
                    let mut ranges = Vec::with_capacity(slice.len());
                    let mut scr_offs = Vec::with_capacity(slice.len());
                    let mut off = 0u64;
                    for b in slice {
                        geoms.push(VkAsGeometryKHR {
                            s_type: STYPE_AS_GEOMETRY_KHR,
                            p_next: null(),
                            geometry_type: VK_GEOMETRY_TYPE_TRIANGLES_KHR,
                            geometry: VkAsGeometryDataKHR {
                                triangles: VkAsGeometryTrianglesDataKHR {
                                    s_type: STYPE_AS_GEOMETRY_TRIANGLES_DATA_KHR,
                                    p_next: null(),
                                    vertex_format: VK_FORMAT_R32G32B32_SFLOAT,
                                    vertex_data: b.vtx_addr,
                                    vertex_stride: 12,
                                    max_vertex: b.vertex_count - 1,
                                    index_type: VK_INDEX_TYPE_UINT32,
                                    index_data: b.idx_addr,
                                    transform_data: 0,
                                },
                            },
                            flags: if b.opaque_geometry {
                                VK_GEOMETRY_OPAQUE_BIT_KHR
                            } else {
                                0
                            },
                        });
                        ranges.push(VkAsBuildRangeInfoKHR {
                            primitive_count: b.prim_count,
                            primitive_offset: 0,
                            first_vertex: 0,
                            transform_offset: 0,
                        });
                        scr_offs.push(off);
                        off += (b.build_scratch_size.max(256) + 255) & !255;
                    }
                    let mut infos = Vec::with_capacity(slice.len());
                    let mut range_ptrs = Vec::with_capacity(slice.len());
                    for (i, b) in slice.iter().enumerate() {
                        let flags = if b.deformable {
                            VK_BUILD_AS_ALLOW_UPDATE_BIT_KHR | VK_BUILD_AS_PREFER_FAST_BUILD_BIT_KHR
                        } else {
                            VK_BUILD_AS_PREFER_FAST_TRACE_BIT_KHR
                        };
                        infos.push(VkAsBuildGeometryInfoKHR {
                            s_type: STYPE_AS_BUILD_GEOMETRY_INFO_KHR,
                            p_next: null(),
                            ty: VK_AS_TYPE_BOTTOM_LEVEL_KHR,
                            flags,
                            mode: VK_BUILD_AS_MODE_BUILD_KHR,
                            src_as: 0,
                            dst_as: b.blas,
                            geometry_count: 1,
                            p_geometries: addr_of!(geoms[i]),
                            pp_geometries: null(),
                            scratch_data: ring_scr_addr + scr_offs[i],
                        });
                        range_ptrs.push(addr_of!(ranges[i]));
                    }
                    (rt.cmd_build_as)(
                        guard.command_buffer,
                        infos.len() as u32,
                        infos.as_ptr(),
                        range_ptrs.as_ptr(),
                    );
                    let _ = (guard.dev_fns.end_command_buffer)(guard.command_buffer);
                    let submit = VkSubmitInfo {
                        s_type: STYPE_SUBMIT_INFO,
                        p_next: null(),
                        wait_semaphore_count: 0,
                        p_wait_semaphores: null(),
                        p_wait_dst_stage_mask: null(),
                        command_buffer_count: 1,
                        p_command_buffers: addr_of!(guard.command_buffer),
                        signal_semaphore_count: 0,
                        p_signal_semaphores: null(),
                    };
                    let _ = (guard.dev_fns.queue_submit)(guard.queue, 1, addr_of!(submit), 0);
                    let _ = (guard.dev_fns.queue_wait_idle)(guard.queue);
                }
                cursor = chunk_end;
            }
            // SAFETY: All initial BLAS builds finished above; frees the single shared scratch buffer.
            unsafe {
                (guard.dev_fns.destroy_buffer)(guard.device, ring_scr_buf, null());
                (guard.dev_fns.free_memory)(guard.device, ring_scr_mem, null());
            }
        }

        let interactive_slack = desc.width >= 640;
        let deform_scratch_cap = if max_deform_scratch == 0 && !interactive_slack {
            0
        } else if interactive_slack {
            sum_deform_scratch
                .max(max_deform_scratch * 4)
                .clamp(4 * 1024 * 1024, 32 * 1024 * 1024)
        } else {
            sum_deform_scratch
                .min(8 * 1024 * 1024)
                .max(max_deform_scratch)
        };
        let (deform_scratch_buf, deform_scratch_mem, deform_scratch_addr) =
            if deform_scratch_cap > 0 {
                let (sb, sm, sr) = guard.create_bda_buffer(
                    &rt,
                    deform_scratch_cap.max(256) + 256,
                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                    None,
                )?;
                (sb, sm, (sr + 255) & !255)
            } else {
                (0, 0, 0)
            };

        let total_packed_verts = packed_vertices.len() as u32;
        let total_packed_tris = packed_triangles.len() as u32;

        // SAFETY: `packed_vertices`, `packed_triangles`, and `desc.materials` are `#[repr(C, align(16))]` POD slices.
        let (verts_bytes, tris_bytes, mats_bytes) = unsafe {
            (
                std::slice::from_raw_parts(
                    packed_vertices.as_ptr().cast::<u8>(),
                    std::mem::size_of_val(packed_vertices.as_slice()),
                ),
                std::slice::from_raw_parts(
                    packed_triangles.as_ptr().cast::<u8>(),
                    std::mem::size_of_val(packed_triangles.as_slice()),
                ),
                std::slice::from_raw_parts(
                    desc.materials.as_ptr().cast::<u8>(),
                    std::mem::size_of_val(desc.materials),
                ),
            )
        };

        let verts_size = if interactive_slack {
            (verts_bytes.len() as u64 * 2).max(48 * 1024 * 1024)
        } else {
            verts_bytes.len() as u64
        };
        let tris_size = if interactive_slack {
            (tris_bytes.len() as u64 * 2).max(16 * 1024 * 1024)
        } else {
            tris_bytes.len() as u64
        };
        // Static/deformable vertex & triangle buffers reside in `DEVICE_LOCAL` VRAM (`TRANSFER_DST` enabled for zero-alloc refits & streaming)!
        let (verts_buf, verts_mem) = guard.create_device_local_buffer(
            verts_size,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            Some(verts_bytes),
            false,
        )?;
        let (tris_buf, tris_mem) = guard.create_device_local_buffer(
            tris_size,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            Some(tris_bytes),
            false,
        )?;
        // Per-slot persistently mapped materials capacity (allocated inside each `FrameInFlightSlot`
        // so CPU updates never race against frame `N-1`'s live material reads!).
        let mats_cap = if interactive_slack {
            mats_bytes.len().max(4_096 * size_of::<GpuMaterial>())
        } else {
            mats_bytes.len().max(1_024 * size_of::<GpuMaterial>())
        };

        // Pure `DEVICE_LOCAL` GDDR7 VRAM buffers (zeroed on GPU via `vkCmdFillBuffer`)!
        let radiance_cache_size = (SHARC_CACHE_CELLS * 16) as u64;
        let caustic_photon_size = (CAUSTIC_GRID_UINT_COUNT * 4) as u64;
        // 32B/pixel `GpuGiReservoir` (`irrAndM` + `depthAndNormal`) and `GpuHistorySample`
        // (`radAndSignedDepth` + `varNormLenFlags`) for exact depth/normal disocclusion rejection!
        let reservoir_size = u64::from(pixel_count) * 32;
        let gbuffer_size = u64::from(pixel_count) * 48;
        let history_size = u64::from(pixel_count) * 32;
        let atrous_size = u64::from(pixel_count) * 16;
        let final_rgba_size = u64::from(pixel_count) * 4;
        let tiles_x = desc.width.div_ceil(16);
        let tiles_y = desc.height.div_ceil(16);
        let ui_tile_bins_size = u64::from(tiles_x * tiles_y) * 256;

        let (radiance_cache_buf, radiance_cache_mem) = guard.create_device_local_buffer(
            radiance_cache_size,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            None,
            true,
        )?;
        let (caustic_photon_buf, caustic_photon_mem) = guard.create_device_local_buffer(
            caustic_photon_size,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            None,
            true,
        )?;
        let cluster_sentinel_words = vec![32u32; CLUSTERED_LIGHT_GRID_UINTS];
        // SAFETY: `cluster_sentinel_words` is a contiguous `u32` Vec of `CLUSTERED_LIGHT_GRID_BYTES` bytes.
        let cluster_sentinel_bytes = unsafe {
            std::slice::from_raw_parts(
                cluster_sentinel_words.as_ptr().cast::<u8>(),
                CLUSTERED_LIGHT_GRID_BYTES as usize,
            )
        };
        let (clustered_light_buf, clustered_light_mem) = guard.create_device_local_buffer(
            CLUSTERED_LIGHT_GRID_BYTES,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            Some(cluster_sentinel_bytes),
            false,
        )?;
        let (sky_lut_buf, sky_lut_mem) = guard.create_device_local_buffer(
            SKY_LUT_BYTES,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            None,
            true,
        )?;
        let (dummy_post_f4_buf, dummy_post_f4_mem) =
            guard.create_device_local_buffer(64, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, None, true)?;
        let res_a = guard.create_device_local_buffer(
            reservoir_size,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            None,
            true,
        )?;
        let res_b = guard.create_device_local_buffer(
            reservoir_size,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            None,
            true,
        )?;
        let (exposure_buf, exposure_mem) =
            guard.create_device_local_buffer(16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, None, true)?;
        let (histogram_buf, histogram_mem) = guard.create_device_local_buffer(
            256 * 4,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            None,
            true,
        )?;
        let (gbuffer_buf, gbuffer_mem) = guard.create_device_local_buffer(
            gbuffer_size,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            None,
            false,
        )?;
        let hist_a = guard.create_device_local_buffer(
            history_size,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            None,
            true,
        )?;
        let hist_b = guard.create_device_local_buffer(
            history_size,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            None,
            true,
        )?;
        let (atrous_buf, atrous_mem) = guard.create_device_local_buffer(
            atrous_size,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            None,
            true,
        )?;
        let (ui_tile_bins_buf, ui_tile_bins_mem) = guard.create_device_local_buffer(
            ui_tile_bins_size,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            None,
            true,
        )?;
        let (final_rgba_buf, final_rgba_mem) = guard.create_device_local_buffer(
            final_rgba_size,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            None,
            false,
        )?;
        let (scaled_rgba_buf, scaled_rgba_mem) = guard.create_device_local_buffer(
            final_rgba_size,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            None,
            false,
        )?;
        let (present_blit_img, present_blit_mem) =
            create_present_blit_image(&guard, desc.width, desc.height)?;
        let (readback_stage_buf, readback_stage_mem) =
            guard.create_host_buffer(final_rgba_size, VK_BUFFER_USAGE_TRANSFER_DST_BIT, None)?;

        let (pbr_atlas_img, pbr_atlas_mem, pbr_atlas_view, pbr_atlas_sampler, atlas_mip_levels) =
            if desc.pbr_atlas_rgba8.is_empty() {
                upload_sparse_tiled_rgba8_atlas(
                    &guard,
                    desc.pbr_atlas_w,
                    desc.pbr_atlas_h,
                    desc.pbr_atlas_tile_px,
                    5,
                    &[],
                )?
            } else {
                upload_mipmapped_rgba8_sampled_atlas(
                    &guard,
                    desc.pbr_atlas_w,
                    desc.pbr_atlas_h,
                    desc.pbr_atlas_tile_px,
                    desc.pbr_atlas_rgba8,
                )?
            };
        let (
            ui_atlas_w,
            ui_atlas_h,
            ui_atlas_tile_px,
            (ui_atlas_img, ui_atlas_mem, ui_atlas_view, ui_atlas_sampler, _),
        ) = if interactive_slack {
            if let Ok(res16k) =
                upload_sparse_tiled_rgba8_atlas(&guard, 16_384, 16_384, 1_024, 1, &[])
            {
                (16_384, 16_384, 1_024, res16k)
            } else {
                let res8k = upload_sparse_tiled_rgba8_atlas(&guard, 8_192, 8_192, 1_024, 1, &[])?;
                (8_192, 8_192, 1_024, res8k)
            }
        } else {
            let res64 = upload_sparse_tiled_rgba8_atlas(&guard, 64, 64, 32, 1, &[])?;
            (64, 64, 32, res64)
        };
        let (hires_array_side, hires_array_layers, hires_array_mips) = if interactive_slack {
            let vram_bytes = guard.largest_device_local_heap_bytes();
            if vram_bytes >= 7 * 1024 * 1024 * 1024 {
                (1_024, HIRES_3D_INTERACTIVE_LAYERS, 7)
            } else {
                (512, HIRES_3D_INTERACTIVE_LAYERS, 6)
            }
        } else {
            (16, 2, 2)
        };
        let (hires_array_img, hires_array_mem, hires_array_view) = create_sparse_rgba8_2d_array(
            &guard,
            hires_array_side,
            hires_array_layers,
            hires_array_mips,
        )?;
        let (sky_strip_w, sky_strip_h, sky_clouds_side) = if interactive_slack {
            (1_536, 256, 512)
        } else {
            (24, 4, 16)
        };
        let sky_init = vec![180u8; (sky_strip_w as usize) * (sky_strip_h as usize) * 4];
        let sky_a = upload_rgba8_sampled_atlas(&guard, sky_strip_w, sky_strip_h, &sky_init)?;
        let sky_b = upload_rgba8_sampled_atlas(&guard, sky_strip_w, sky_strip_h, &sky_init)?;
        let clouds_init = vec![255u8; (sky_clouds_side as usize) * (sky_clouds_side as usize) * 4];
        let (sky_clouds_img, sky_clouds_mem, sky_clouds_view, sky_clouds_sampler) =
            upload_rgba8_sampled_atlas(&guard, sky_clouds_side, sky_clouds_side, &clouds_init)?;
        let (msdf_atlas_img, msdf_atlas_mem, msdf_atlas_view, msdf_atlas_sampler) =
            upload_rgba8_sampled_atlas(
                &guard,
                desc.msdf_atlas_w,
                desc.msdf_atlas_h,
                desc.msdf_atlas_rgba8,
            )?;

        let rt_bindings = [
            VkDescriptorSetLayoutBinding {
                binding: 0,
                descriptor_type: VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR,
                descriptor_count: 1,
                stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
                p_immutable_samplers: null(),
            },
            sbo_binding(1),
            sbo_binding(2),
            sbo_binding(3),
            sbo_binding(4),
            sbo_binding(5),
            sbo_binding(6),
            sbo_binding(7),
            sbo_binding(8),
            VkDescriptorSetLayoutBinding {
                binding: 9,
                descriptor_type: VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                descriptor_count: 1,
                stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
                p_immutable_samplers: null(),
            },
            VkDescriptorSetLayoutBinding {
                binding: 10,
                descriptor_type: VK_DESCRIPTOR_TYPE_SAMPLER,
                descriptor_count: 1,
                stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
                p_immutable_samplers: null(),
            },
            sbo_binding(11),
            sbo_binding(12),
            sbo_binding(13),
            sbo_binding(14),
            VkDescriptorSetLayoutBinding {
                binding: 15,
                descriptor_type: VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                descriptor_count: 1,
                stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
                p_immutable_samplers: null(),
            },
            VkDescriptorSetLayoutBinding {
                binding: 16,
                descriptor_type: VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                descriptor_count: 1,
                stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
                p_immutable_samplers: null(),
            },
            VkDescriptorSetLayoutBinding {
                binding: 17,
                descriptor_type: VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                descriptor_count: 1,
                stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
                p_immutable_samplers: null(),
            },
            VkDescriptorSetLayoutBinding {
                binding: 18,
                descriptor_type: VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                descriptor_count: 1,
                stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
                p_immutable_samplers: null(),
            },
            VkDescriptorSetLayoutBinding {
                binding: 19,
                descriptor_type: VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                descriptor_count: MAX_BINDLESS_3D_TEXTURES,
                stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
                p_immutable_samplers: null(),
            },
            sbo_binding(20),
            sbo_binding(21),
        ];
        let post_bindings = [
            sbo_binding(0),
            sbo_binding(1),
            sbo_binding(2),
            sbo_binding(3),
            sbo_binding(4),
            sbo_binding(5),
            sbo_binding(6),
            sbo_binding(7),
            sbo_binding(8),
            sbo_binding(9),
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

        let photon_pso =
            compile_cached_pso(&guard, desc.photon_spirv, desc.photon_entry, &rt_bindings)?;
        let rt_pso = compile_cached_pso(&guard, desc.rt_spirv, desc.rt_entry, &rt_bindings)?;
        let hist_build_pso = compile_cached_pso(
            &guard,
            desc.hist_build_spirv,
            desc.hist_build_entry,
            &post_bindings,
        )?;
        let hist_resolve_pso = compile_cached_pso(
            &guard,
            desc.hist_resolve_spirv,
            desc.hist_resolve_entry,
            &post_bindings,
        )?;
        let atrous_pso = if let Some(atrous_spv) = desc.atrous_spirv {
            Some(compile_cached_pso(
                &guard,
                atrous_spv,
                desc.atrous_entry,
                &post_bindings,
            )?)
        } else {
            None
        };
        let post_pso =
            compile_cached_pso(&guard, desc.post_spirv, desc.post_entry, &post_bindings)?;
        let ui_bin_pso =
            compile_cached_pso(&guard, desc.ui_bin_spirv, desc.ui_bin_entry, &ui_bindings)?;
        let ui_pso = compile_cached_pso(&guard, desc.ui_spirv, desc.ui_entry, &ui_bindings)?;
        let skin_bindings = [
            sbo_binding(0),
            sbo_binding(1),
            sbo_binding(2),
            sbo_binding(3),
            sbo_binding(4),
            sbo_binding(5),
        ];
        let mut skin_dsl: VkDescriptorSetLayout = 0;
        let fsr_bindings = [sbo_binding(0), sbo_binding(1), sbo_binding(2)];
        let mut fsr_dsl: VkDescriptorSetLayout = 0;
        let xray_sim_bindings = [
            sbo_binding(0),
            sbo_binding(1),
            sbo_binding(2),
            sbo_binding(3),
            sbo_binding(4),
            sbo_binding(5),
            sbo_binding(6),
            sbo_binding(7),
            sbo_binding(8),
            sbo_binding(9),
            sbo_binding(10),
            sbo_binding(11),
        ];
        let mut xray_sim_dsl: VkDescriptorSetLayout = 0;
        let xray_exp_bindings = [
            sbo_binding(0),
            sbo_binding(1),
            sbo_binding(2),
            sbo_binding(3),
            sbo_binding(4),
            sbo_binding(5),
        ];
        let mut xray_exp_dsl: VkDescriptorSetLayout = 0;
        // SAFETY: Creates descriptor set layouts for `csSkinVerticesBatch`, `csFsrEasuRcasUpscale`, and `xray_particles_gpu.slang`.
        unsafe {
            let dsl_ci = VkDescriptorSetLayoutCreateInfo {
                s_type: STYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                p_next: null(),
                flags: 0,
                binding_count: skin_bindings.len() as u32,
                p_bindings: skin_bindings.as_ptr(),
            };
            let _ = (guard.dev_fns.create_descriptor_set_layout)(
                guard.device,
                addr_of!(dsl_ci),
                null(),
                addr_of_mut!(skin_dsl),
            );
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
            let xsim_dsl_ci = VkDescriptorSetLayoutCreateInfo {
                s_type: STYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                p_next: null(),
                flags: 0,
                binding_count: xray_sim_bindings.len() as u32,
                p_bindings: xray_sim_bindings.as_ptr(),
            };
            let _ = (guard.dev_fns.create_descriptor_set_layout)(
                guard.device,
                addr_of!(xsim_dsl_ci),
                null(),
                addr_of_mut!(xray_sim_dsl),
            );
            let xexp_dsl_ci = VkDescriptorSetLayoutCreateInfo {
                s_type: STYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                p_next: null(),
                flags: 0,
                binding_count: xray_exp_bindings.len() as u32,
                p_bindings: xray_exp_bindings.as_ptr(),
            };
            let _ = (guard.dev_fns.create_descriptor_set_layout)(
                guard.device,
                addr_of!(xexp_dsl_ci),
                null(),
                addr_of_mut!(xray_exp_dsl),
            );
        }

        let single_tile_mip_cap =
            ((desc.pbr_atlas_tile_px.max(16) as usize).pow(2) * 6).max(64 * 1024);
        let tile_upload_cap = if interactive_slack {
            24 * 1024 * 1024
        } else {
            (single_tile_mip_cap * 4).clamp(512 * 1024, 8 * 1024 * 1024)
        };
        let deform_pos_cap = if interactive_slack {
            deform_pos_total_bytes + 12 * 1024 * 1024
        } else {
            deform_pos_total_bytes
        };
        let deform_ssbo_cap = if interactive_slack {
            deform_ssbo_total_bytes + 40 * 1024 * 1024
        } else {
            deform_ssbo_total_bytes
        };
        let deform_gpu_pos_cap = deform_pos_cap as u64;
        let (deform_gpu_pos_buf, deform_gpu_pos_mem) = if deform_gpu_pos_cap > 0 {
            guard.create_device_local_buffer(
                deform_gpu_pos_cap,
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                None,
                false,
            )?
        } else {
            (0, 0)
        };
        let skin_bind_upload = if deform_ssbo_cap > 0 {
            Some(alloc_persistent_upload(
                &guard,
                if interactive_slack {
                    (deform_ssbo_total_bytes * 2 + 40 * 1024 * 1024).max(64 * 1024 * 1024)
                } else {
                    (deform_ssbo_total_bytes * 2).max(64 * 1024)
                },
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                None,
            )?)
        } else {
            None
        };

        // Pre-allocate `FRAMES_IN_FLIGHT = 2` ring slots (command pools, descriptor sets, reusable TLAS, & upload arenas)!
        let mut ring_slots = Vec::with_capacity(FRAMES_IN_FLIGHT);
        for _ in 0..FRAMES_IN_FLIGHT {
            let inst_upload = alloc_persistent_upload(
                &guard,
                MAX_RING_INSTANCES * size_of::<VkAsInstanceKHR>(),
                VK_BUFFER_USAGE_AS_BUILD_INPUT_READ_ONLY_BIT_KHR,
                Some(&rt),
            )?;
            let meta_upload = alloc_persistent_upload(
                &guard,
                MAX_RING_INSTANCES * size_of::<RendererInstance>(),
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                None,
            )?;
            let uni_upload = alloc_persistent_upload(
                &guard,
                size_of::<GpuFrameUniforms>(),
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                None,
            )?;
            let lights_upload = alloc_persistent_upload(
                &guard,
                MAX_RING_LIGHTS * size_of::<GpuPunctualLight>(),
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                None,
            )?;
            let stamps_upload = alloc_persistent_upload(
                &guard,
                MAX_RING_STAMPS * size_of::<GpuPhysicsSurfaceStamp>(),
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                None,
            )?;
            let ui_u_upload =
                alloc_persistent_upload(&guard, 16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, None)?;
            let fsr_uni_upload =
                alloc_persistent_upload(&guard, 32, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, None)?;
            let ui_q_upload = alloc_persistent_upload(
                &guard,
                MAX_RING_UI_QUADS * 64,
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                None,
            )?;
            let ui_g_upload = alloc_persistent_upload(
                &guard,
                MAX_RING_UI_GLYPHS * 48,
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                None,
            )?;
            let overlay_cap =
                MAX_RING_OVERLAY_BYTES.max(32 + (desc.width as usize) * (desc.height as usize) * 4);
            let overlay_upload = alloc_persistent_upload(
                &guard,
                overlay_cap,
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                None,
            )?;
            let tile_upload = alloc_persistent_upload(
                &guard,
                tile_upload_cap,
                VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                None,
            )?;

            let max_inst_u32 = MAX_RING_INSTANCES as u32;
            let tlas_geom = VkAsGeometryKHR {
                s_type: STYPE_AS_GEOMETRY_KHR,
                p_next: null(),
                geometry_type: VK_GEOMETRY_TYPE_INSTANCES_KHR,
                geometry: VkAsGeometryDataKHR {
                    instances: VkAsGeometryInstancesDataKHR {
                        s_type: STYPE_AS_GEOMETRY_INSTANCES_DATA_KHR,
                        p_next: null(),
                        array_of_pointers: 0,
                        data: inst_upload.dev_addr,
                    },
                },
                flags: 0,
            };
            let tlas_bi_query = VkAsBuildGeometryInfoKHR {
                s_type: STYPE_AS_BUILD_GEOMETRY_INFO_KHR,
                p_next: null(),
                ty: VK_AS_TYPE_TOP_LEVEL_KHR,
                flags: VK_BUILD_AS_PREFER_FAST_BUILD_BIT_KHR,
                mode: VK_BUILD_AS_MODE_BUILD_KHR,
                src_as: 0,
                dst_as: 0,
                geometry_count: 1,
                p_geometries: addr_of!(tlas_geom),
                pp_geometries: null(),
                scratch_data: 0,
            };
            let mut tlas_sizes = VkAsBuildSizesInfoKHR {
                s_type: STYPE_AS_BUILD_SIZES_INFO_KHR,
                p_next: null_mut(),
                acceleration_structure_size: 0,
                update_scratch_size: 0,
                build_scratch_size: 0,
            };
            // SAFETY: Queries max `TLAS` storage & scratch sizes once per ring slot.
            unsafe {
                (rt.get_build_sizes)(
                    guard.device,
                    VK_AS_BUILD_TYPE_DEVICE_KHR,
                    addr_of!(tlas_bi_query),
                    addr_of!(max_inst_u32),
                    addr_of_mut!(tlas_sizes),
                );
            }
            let (tlas_buf, tlas_mem, _) = guard.create_bda_buffer(
                &rt,
                tlas_sizes.acceleration_structure_size.max(256),
                VK_BUFFER_USAGE_AS_STORAGE_BIT_KHR,
                None,
            )?;
            let (tlas_scratch_buf, tlas_scratch_mem, raw_scratch) = guard.create_bda_buffer(
                &rt,
                tlas_sizes.build_scratch_size.max(256) + 256,
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                None,
            )?;

            let mut cmd_pool: VkCommandPool = 0;
            let mut cmd_buf: VkCommandBuffer = 0;
            let mut desc_pool: VkDescriptorPool = 0;
            let mut desc_sets = [0u64; 7];
            let mut tlas: VkAccelerationStructureKHR = 0;
            let mut query_pool: VkQueryPool = 0;
            let mut image_available_sem: VkSemaphore = 0;

            // SAFETY: Creates dedicated per-slot command pool, command buffer, `TLAS` handle, acquire semaphore, timestamp pool, and descriptor sets.
            unsafe {
                let sem_ci = VkSemaphoreCreateInfo {
                    s_type: STYPE_SEMAPHORE_CREATE_INFO,
                    p_next: null(),
                    flags: 0,
                };
                let _ = (guard.dev_fns.create_semaphore)(
                    guard.device,
                    addr_of!(sem_ci),
                    null(),
                    addr_of_mut!(image_available_sem),
                );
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
                let cp_ci = VkCommandPoolCreateInfo {
                    s_type: STYPE_COMMAND_POOL_CREATE_INFO,
                    p_next: null(),
                    flags: VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
                    queue_family_index: guard.queue_family_index,
                };
                let _ = (guard.dev_fns.create_command_pool)(
                    guard.device,
                    addr_of!(cp_ci),
                    null(),
                    addr_of_mut!(cmd_pool),
                );
                let cb_ai = VkCommandBufferAllocateInfo {
                    s_type: STYPE_COMMAND_BUFFER_ALLOCATE_INFO,
                    p_next: null(),
                    command_pool: cmd_pool,
                    level: VK_COMMAND_BUFFER_LEVEL_PRIMARY,
                    command_buffer_count: 1,
                };
                let _ = (guard.dev_fns.allocate_command_buffers)(
                    guard.device,
                    addr_of!(cb_ai),
                    addr_of_mut!(cmd_buf),
                );
                let as_ci = VkAsCreateInfoKHR {
                    s_type: STYPE_AS_CREATE_INFO_KHR,
                    p_next: null(),
                    create_flags: 0,
                    buffer: tlas_buf,
                    offset: 0,
                    size: tlas_sizes.acceleration_structure_size.max(256),
                    ty: VK_AS_TYPE_TOP_LEVEL_KHR,
                    device_address: 0,
                };
                if (rt.create_as)(guard.device, addr_of!(as_ci), null(), addr_of_mut!(tlas))
                    != VK_SUCCESS
                {
                    return Err(RhiError::BackendInitFailed);
                }

                let pool_sizes = [
                    VkDescriptorPoolSize {
                        ty: VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR,
                        descriptor_count: 2,
                    },
                    VkDescriptorPoolSize {
                        ty: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                        descriptor_count: 96,
                    },
                    VkDescriptorPoolSize {
                        ty: VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                        descriptor_count: 12 + MAX_BINDLESS_3D_TEXTURES,
                    },
                    VkDescriptorPoolSize {
                        ty: VK_DESCRIPTOR_TYPE_SAMPLER,
                        descriptor_count: 4,
                    },
                ];
                let dp_ci = VkDescriptorPoolCreateInfo {
                    s_type: STYPE_DESCRIPTOR_POOL_CREATE_INFO,
                    p_next: null(),
                    flags: 0,
                    max_sets: 7,
                    pool_size_count: pool_sizes.len() as u32,
                    p_pool_sizes: pool_sizes.as_ptr(),
                };
                let _ = (guard.dev_fns.create_descriptor_pool)(
                    guard.device,
                    addr_of!(dp_ci),
                    null(),
                    addr_of_mut!(desc_pool),
                );
                let set_layouts = [
                    rt_pso.dsl,
                    post_pso.dsl,
                    ui_pso.dsl,
                    skin_dsl,
                    fsr_dsl,
                    xray_sim_dsl,
                    xray_exp_dsl,
                ];
                let ds_ai = VkDescriptorSetAllocateInfo {
                    s_type: STYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
                    p_next: null(),
                    descriptor_pool: desc_pool,
                    descriptor_set_count: 7,
                    p_set_layouts: set_layouts.as_ptr(),
                };
                let _ = (guard.dev_fns.allocate_descriptor_sets)(
                    guard.device,
                    addr_of!(ds_ai),
                    desc_sets.as_mut_ptr(),
                );
                let init_bindless_iis = vec![
                    VkDescriptorImageInfo {
                        sampler: 0,
                        image_view: pbr_atlas_view,
                        image_layout: VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                    };
                    MAX_BINDLESS_3D_TEXTURES as usize
                ];
                let init_bindless_write = VkWriteDescriptorSet {
                    s_type: STYPE_WRITE_DESCRIPTOR_SET,
                    p_next: null(),
                    dst_set: desc_sets[0],
                    dst_binding: 19,
                    dst_array_element: 0,
                    descriptor_count: MAX_BINDLESS_3D_TEXTURES,
                    descriptor_type: VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                    p_image_info: init_bindless_iis.as_ptr().cast::<c_void>(),
                    p_buffer_info: null(),
                    p_texel_buffer_view: null(),
                };
                (guard.dev_fns.update_descriptor_sets)(
                    guard.device,
                    1,
                    addr_of!(init_bindless_write),
                    0,
                    null(),
                );
            }

            let (
                deform_pos_upload,
                deform_ssbo_upload,
                skin_jobs_upload,
                skin_curr_bones_upload,
                skin_prev_bones_upload,
            ) = if deform_ssbo_cap > 0 {
                let bone_cap = if interactive_slack {
                    MAX_SKIN_BONES_PER_FRAME * 64
                } else {
                    256 * 64
                };
                (
                    Some(alloc_persistent_upload(
                        &guard,
                        deform_pos_cap,
                        VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                        None,
                    )?),
                    Some(alloc_persistent_upload(
                        &guard,
                        deform_ssbo_cap,
                        VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                        None,
                    )?),
                    Some(alloc_persistent_upload(
                        &guard,
                        MAX_SKIN_JOBS_PER_FRAME * size_of::<GpuSkinBatchJob>(),
                        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                        None,
                    )?),
                    Some(alloc_persistent_upload(
                        &guard,
                        bone_cap,
                        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                        None,
                    )?),
                    Some(alloc_persistent_upload(
                        &guard,
                        bone_cap,
                        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                        None,
                    )?),
                )
            } else {
                (None, None, None, None, None)
            };

            let mats_upload = alloc_persistent_upload(
                &guard,
                mats_cap,
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                None,
            )?;
            mats_upload.write_bytes(mats_bytes);

            ring_slots.push(FrameInFlightSlot {
                cmd_pool,
                cmd_buf,
                desc_pool,
                desc_sets,
                tlas,
                tlas_buf,
                tlas_mem,
                tlas_scratch_buf,
                tlas_scratch_mem,
                tlas_scratch_addr: (raw_scratch + 255) & !255,
                inst_upload,
                meta_upload,
                mats_upload,
                mats_synced_gen: 1,
                uni_upload,
                lights_upload,
                stamps_upload,
                ui_u_upload,
                fsr_uni_upload,
                ui_q_upload,
                ui_g_upload,
                overlay_upload,
                tile_upload,
                deform_pos_upload,
                deform_ssbo_upload,
                skin_jobs_upload,
                skin_curr_bones_upload,
                skin_prev_bones_upload,
                xray_uni_upload: None,
                xray_inputs_upload: None,
                xray_exp_uni_upload: None,
                xray_spans_upload: None,
                xray_clears_upload: None,
                xray_status_readback: None,
                xray_status_epoch: 0,
                xray_status_count: 0,
                dirty_bindless_slots: Vec::new(),
                retired_stream_buffers: Vec::new(),
                cached_desc_key: None,
                skin_desc_bound: false,
                xray_sim_desc_key: None,
                xray_exp_desc_key: None,
                image_available_sem,
                query_pool,
                query_ready: false,
                in_flight_timeline: 0,
            });
        }
        drop(guard);

        Ok(Self {
            hw,
            width: desc.width,
            height: desc.height,
            atlas_w: desc.pbr_atlas_w,
            atlas_h: desc.pbr_atlas_h,
            atlas_tile_px: desc.pbr_atlas_tile_px.max(16),
            atlas_mip_levels,
            ui_atlas_w,
            ui_atlas_h,
            ui_atlas_tile_px,
            hires_array_side,
            hires_array_layers,
            hires_array_mips,
            hires_array_img,
            hires_array_mem,
            hires_array_view,
            sky_strip_w,
            sky_strip_h,
            sky_strips: [sky_a, sky_b],
            sky_strips_ready: [false, false],
            sky_clouds_side,
            sky_clouds_img,
            sky_clouds_mem,
            sky_clouds_view,
            sky_clouds_sampler,
            sky_clouds_ready: false,
            blas_entries,
            blas_opaque_flags,
            mat_is_particle: desc
                .materials
                .iter()
                .map(|m| m.splat_params[3] >= 0.5)
                .collect(),
            mat_is_caustic: desc.materials.iter().map(is_caustic_material).collect(),
            blas_deform_offsets,
            deform_scratch_buf,
            deform_scratch_mem,
            deform_scratch_addr,
            deform_scratch_cap,
            deform_gpu_pos_buf,
            deform_gpu_pos_mem,
            deform_gpu_pos_cap,
            skin_dsl,
            skin_pso: None,
            fsr_dsl,
            fsr_pso: None,
            xray_sim_dsl,
            xray_exp_dsl,
            xray_sim: None,
            gpu_vfx_pool: None,
            queued_xray_dispatches: Vec::new(),
            latest_xray_status: None,
            bindless_textures: vec![None; MAX_BINDLESS_3D_TEXTURES as usize],
            retired_bindless_images: Vec::new(),
            render_scale: 1.0,
            prev_applied_scale: 1.0,
            fsr_sharpness: 0.25,
            skin_bind_upload,
            skin_bind_cursor: 0,
            mesh_skin_ranges: BTreeMap::new(),
            queued_gpu_skin_jobs: Vec::new(),
            queued_mesh_streams: Vec::new(),
            pending_deform_pos_bytes: vec![0u8; deform_pos_total_bytes],
            pending_deform_ssbo_bytes: vec![0u8; deform_ssbo_total_bytes],
            pending_blas_refits: Vec::with_capacity(desc.meshes.len()),
            vk_instances_scratch: Vec::with_capacity(256),
            instance_metas_scratch: Vec::with_capacity(256),
            total_packed_verts,
            total_packed_tris,
            verts_buf,
            verts_mem,
            verts_size,
            tris_buf,
            tris_mem,
            tris_size,
            mats_cap_bytes: mats_cap,
            cached_materials: desc.materials.to_vec(),
            materials_generation: 1,
            radiance_cache_buf,
            radiance_cache_mem,
            radiance_cache_size,
            caustic_photon_buf,
            caustic_photon_mem,
            caustic_photon_size,
            clustered_light_buf,
            clustered_light_mem,
            cluster_light_pso: None,
            sky_lut_buf,
            sky_lut_mem,
            sky_lut_pso: None,
            dummy_post_f4_buf,
            dummy_post_f4_mem,
            temporal_reproject_pso: None,
            rt_froxel_fog: None,
            dual_kawase_bloom: None,
            foliage_wind: None,
            rain_wetness_override: -1.0,
            puddle_coverage_override: -1.0,
            desc_epoch: 1,
            reservoir_bufs: [res_a, res_b],
            reservoir_size,
            exposure_buf,
            exposure_mem,
            histogram_buf,
            histogram_mem,
            gbuffer_buf,
            gbuffer_mem,
            gbuffer_size,
            history_bufs: [hist_a, hist_b],
            history_size,
            history_parity: 0,
            atrous_buf,
            atrous_mem,
            atrous_size,
            ui_tile_bins_buf,
            ui_tile_bins_mem,
            ui_tile_bins_size,
            final_rgba_buf,
            final_rgba_mem,
            final_rgba_size,
            scaled_rgba_buf,
            scaled_rgba_mem,
            present_blit_img,
            present_blit_mem,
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
            photon_pso,
            rt_pso,
            hist_build_pso,
            hist_resolve_pso,
            atrous_pso,
            post_pso,
            ui_bin_pso,
            ui_pso,
            ring_slots,
            queued_tile_updates: Vec::new(),
            queued_ui_tile_updates: Vec::new(),
            queued_hires_updates: Vec::new(),
            ring_cursor: 0,
            last_submitted_timeline: 0,
            frames_rendered: 0,
            blas_refits_executed: 0,
            mesh_streams_executed: 0,
            resizes_executed: 0,
            zero_copy_presents: 0,
            last_gpu_timings: GpuFrameTimings::default(),
        })
    }
}
