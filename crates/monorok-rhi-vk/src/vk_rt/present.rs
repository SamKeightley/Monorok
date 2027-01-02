use std::ffi::c_void;
use std::mem::size_of;
use std::ptr::{addr_of, addr_of_mut, null, null_mut};

use monorok_rhi::RhiError;

use crate::vk_hal::imp::{
    VkBuffer, VkCommandBufferBeginInfo, VkDeviceMemory, VkExtent3D, VkImageMemoryBarrier,
    VkImageSubresourceRange, VkSemaphoreWaitInfo, VkSubmitInfo, VkTimelineSemaphoreSubmitInfo,
    STYPE_COMMAND_BUFFER_BEGIN_INFO, STYPE_IMAGE_MEMORY_BARRIER, STYPE_SEMAPHORE_WAIT_INFO,
    STYPE_SUBMIT_INFO, STYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO, VK_ACCESS_TRANSFER_WRITE_BIT,
    VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, VK_ERROR_DEVICE_LOST, VK_IMAGE_ASPECT_COLOR_BIT,
    VK_IMAGE_LAYOUT_PRESENT_SRC_KHR, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
    VK_IMAGE_LAYOUT_UNDEFINED, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
    VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_SUBOPTIMAL_KHR,
    VK_SUCCESS,
};

#[allow(clippy::wildcard_imports)]
use super::*;

impl VulkanHardwareRuntime {
    pub(crate) fn present_rgba8_frame(
        &mut self,
        src_w: u32,
        src_h: u32,
        rgba8: &[u8],
        requested_timeline: u64,
    ) -> Result<u64, RhiError> {
        self.present_rgba8_letterboxed(src_w, src_h, rgba8, None, requested_timeline)
    }

    #[allow(clippy::too_many_lines)]
    pub(crate) fn present_rgba8_letterboxed(
        &mut self,
        src_w: u32,
        src_h: u32,
        rgba8: &[u8],
        dst_rect: Option<[u32; 4]>,
        requested_timeline: u64,
    ) -> Result<u64, RhiError> {
        let next_timeline_value = requested_timeline.max(self.last_signaled_timeline + 1);
        self.last_signaled_timeline = next_timeline_value;
        let Some(sc_info) = self.swapchain.as_ref().map(|s| {
            (
                s.extent.width,
                s.extent.height,
                s.image_format,
                s.present_stage_buf,
                s.present_stage_mapped,
                s.present_stage_cap,
            )
        }) else {
            return self.submit_frame(next_timeline_value);
        };
        let (dst_w, dst_h, fmt, stage_buf, stage_mapped, stage_cap) = sc_info;
        let pixel_bytes = (dst_w as usize) * (dst_h as usize) * 4;
        if src_w == 0
            || src_h == 0
            || dst_w == 0
            || dst_h == 0
            || stage_buf == 0
            || stage_mapped == 0
            || stage_cap < pixel_bytes
            || rgba8.len() < (src_w as usize) * (src_h as usize) * 4
        {
            return self.submit_frame(next_timeline_value);
        }

        let swizzle_bgra = fmt == VK_FORMAT_B8G8R8A8_UNORM || fmt == VK_FORMAT_B8G8R8A8_SRGB;
        let [rx, ry, rw, rh] = dst_rect.unwrap_or([0, 0, dst_w, dst_h]);
        let rx_end = rx.saturating_add(rw).min(dst_w);
        let ry_end = ry.saturating_add(rh).min(dst_h);

        // SAFETY: `stage_mapped` points to the swapchain's persistently mapped host-coherent staging
        // buffer of `stage_cap >= pixel_bytes` bytes; previous transfers completed at the end of the prior call.
        let upload: &mut [u8] =
            unsafe { std::slice::from_raw_parts_mut(stage_mapped as *mut u8, pixel_bytes) };

        if src_w == dst_w
            && src_h == dst_h
            && rx == 0
            && ry == 0
            && rw == dst_w
            && rh == dst_h
            && !swizzle_bgra
        {
            upload.copy_from_slice(&rgba8[..pixel_bytes]);
        } else {
            if rx > 0 || ry > 0 || rx_end < dst_w || ry_end < dst_h {
                upload.fill(0);
            }
            if rw > 0 && rh > 0 {
                for y in ry.min(dst_h)..ry_end {
                    let sy = (((u64::from(y - ry) * u64::from(src_h)) / u64::from(rh)) as u32)
                        .min(src_h - 1);
                    let dst_row = (y as usize) * (dst_w as usize) * 4;
                    let src_row = (sy as usize) * (src_w as usize) * 4;
                    if src_w == rw && !swizzle_bgra {
                        let copy_w = (rx_end - rx.min(dst_w)) as usize;
                        let d0 = dst_row + (rx as usize) * 4;
                        upload[d0..d0 + copy_w * 4]
                            .copy_from_slice(&rgba8[src_row..src_row + copy_w * 4]);
                    } else {
                        for x in rx.min(dst_w)..rx_end {
                            let sx = (((u64::from(x - rx) * u64::from(src_w)) / u64::from(rw))
                                as u32)
                                .min(src_w - 1);
                            let s_idx = src_row + (sx as usize) * 4;
                            let d_idx = dst_row + (x as usize) * 4;
                            if swizzle_bgra {
                                upload[d_idx] = rgba8[s_idx + 2];
                                upload[d_idx + 1] = rgba8[s_idx + 1];
                                upload[d_idx + 2] = rgba8[s_idx];
                                upload[d_idx + 3] = 255;
                            } else {
                                upload[d_idx..d_idx + 4].copy_from_slice(&rgba8[s_idx..s_idx + 4]);
                            }
                        }
                    }
                }
            }
        }

        let (Some(sc), Some(acquire_fn)) =
            (self.swapchain.as_ref(), self.dev_fns.acquire_next_image_khr)
        else {
            return Err(RhiError::BackendInitFailed);
        };

        let mut img_idx = 0u32;
        // SAFETY: Acquires swapchain image and blits `stage_buf` via `vkCmdCopyBufferToImage`.
        let acq_res = unsafe {
            let _ = (self.dev_fns.reset_command_pool)(self.device, self.command_pool, 0);
            let begin = VkCommandBufferBeginInfo {
                s_type: STYPE_COMMAND_BUFFER_BEGIN_INFO,
                p_next: null(),
                flags: VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
                p_inheritance_info: null(),
            };
            let _ = (self.dev_fns.begin_command_buffer)(self.command_buffer, addr_of!(begin));
            acquire_fn(
                self.device,
                sc.swapchain,
                1_000_000_000,
                0,
                sc.acquire_fence,
                addr_of_mut!(img_idx),
            )
        };

        let mut present_sem = 0u64;
        let mut acquired = None;
        if acq_res == VK_SUCCESS || acq_res == VK_SUBOPTIMAL_KHR {
            if acq_res == VK_SUBOPTIMAL_KHR {
                sc.mark_out_of_date();
            }
            let img = sc.images[img_idx as usize];
            present_sem = sc.next_present_semaphore();
            acquired = Some(img_idx);
            let range = VkImageSubresourceRange {
                aspect_mask: VK_IMAGE_ASPECT_COLOR_BIT,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            };
            let to_dst = VkImageMemoryBarrier {
                s_type: STYPE_IMAGE_MEMORY_BARRIER,
                p_next: null(),
                src_access_mask: 0,
                dst_access_mask: VK_ACCESS_TRANSFER_WRITE_BIT,
                old_layout: VK_IMAGE_LAYOUT_UNDEFINED,
                new_layout: VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                src_queue_family_index: u32::MAX,
                dst_queue_family_index: u32::MAX,
                image: img,
                subresource_range: range,
            };
            let copy_region = VkBufferImageCopy {
                buffer_offset: 0,
                buffer_row_length: 0,
                buffer_image_height: 0,
                image_subresource: VkImageSubresourceLayers {
                    aspect_mask: VK_IMAGE_ASPECT_COLOR_BIT,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                },
                image_offset: VkOffset3D { x: 0, y: 0, z: 0 },
                image_extent: VkExtent3D {
                    width: dst_w,
                    height: dst_h,
                    depth: 1,
                },
            };
            let to_present = VkImageMemoryBarrier {
                s_type: STYPE_IMAGE_MEMORY_BARRIER,
                p_next: null(),
                src_access_mask: VK_ACCESS_TRANSFER_WRITE_BIT,
                dst_access_mask: 0,
                old_layout: VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                new_layout: VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
                src_queue_family_index: u32::MAX,
                dst_queue_family_index: u32::MAX,
                image: img,
                subresource_range: range,
            };
            // SAFETY: Waits on acquire fence, transitions swapchain image, copies RGBA8/BGRA8 buffer, transitions to PRESENT_SRC_KHR.
            unsafe {
                let _ = (self.dev_fns.wait_for_fences)(
                    self.device,
                    1,
                    addr_of!(sc.acquire_fence),
                    1,
                    1_000_000_000,
                );
                let _ = (self.dev_fns.reset_fences)(self.device, 1, addr_of!(sc.acquire_fence));
                (self.dev_fns.cmd_pipeline_barrier)(
                    self.command_buffer,
                    VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                    VK_PIPELINE_STAGE_TRANSFER_BIT,
                    0,
                    0,
                    null(),
                    0,
                    null(),
                    1,
                    addr_of!(to_dst),
                );
                (self.dev_fns.cmd_copy_buffer_to_image)(
                    self.command_buffer,
                    stage_buf,
                    img,
                    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                    1,
                    addr_of!(copy_region),
                );
                (self.dev_fns.cmd_pipeline_barrier)(
                    self.command_buffer,
                    VK_PIPELINE_STAGE_TRANSFER_BIT,
                    VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                    0,
                    0,
                    null(),
                    0,
                    null(),
                    1,
                    addr_of!(to_present),
                );
            }
        }

        // SAFETY: Submits, presents, waits for timeline completion, and frees `stage_buf`.
        let res = unsafe {
            let _ = (self.dev_fns.end_command_buffer)(self.command_buffer);
            let sig_sems = [self.timeline_semaphore, present_sem];
            let sig_vals = [next_timeline_value, 0u64];
            let sig_count = if acquired.is_some() { 2u32 } else { 1u32 };
            let tl_submit = VkTimelineSemaphoreSubmitInfo {
                s_type: STYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO,
                p_next: null(),
                wait_semaphore_value_count: 0,
                p_wait_semaphore_values: null(),
                signal_semaphore_value_count: sig_count,
                p_signal_semaphore_values: sig_vals.as_ptr(),
            };
            let submit = VkSubmitInfo {
                s_type: STYPE_SUBMIT_INFO,
                p_next: addr_of!(tl_submit).cast::<c_void>(),
                wait_semaphore_count: 0,
                p_wait_semaphores: null(),
                p_wait_dst_stage_mask: null(),
                command_buffer_count: 1,
                p_command_buffers: addr_of!(self.command_buffer),
                signal_semaphore_count: sig_count,
                p_signal_semaphores: sig_sems.as_ptr(),
            };
            let sr = (self.dev_fns.queue_submit)(self.queue, 1, addr_of!(submit), 0);
            if let (Some(idx), Some(sc_ref), Some(pres_fn)) = (
                acquired,
                self.swapchain.as_ref(),
                self.dev_fns.queue_present_khr,
            ) {
                let pi = crate::vk_hal::imp::VkPresentInfoKHR {
                    s_type: crate::vk_hal::imp::STYPE_PRESENT_INFO_KHR,
                    p_next: null(),
                    wait_semaphore_count: 1,
                    p_wait_semaphores: addr_of!(present_sem),
                    swapchain_count: 1,
                    p_swapchains: addr_of!(sc_ref.swapchain),
                    p_image_indices: addr_of!(idx),
                    p_results: null_mut(),
                };
                let _ = pres_fn(self.queue, addr_of!(pi));
                let _ = (self.dev_fns.queue_wait_idle)(self.queue);
            }
            let wait = VkSemaphoreWaitInfo {
                s_type: STYPE_SEMAPHORE_WAIT_INFO,
                p_next: null(),
                flags: 0,
                semaphore_count: 1,
                p_semaphores: addr_of!(self.timeline_semaphore),
                p_values: addr_of!(next_timeline_value),
            };
            let _ = (self.dev_fns.wait_semaphores)(self.device, addr_of!(wait), 1_000_000_000);
            if sr == VK_ERROR_DEVICE_LOST {
                Err(RhiError::DeviceLost)
            } else if sr != VK_SUCCESS {
                Err(RhiError::BackendInitFailed)
            } else {
                Ok(next_timeline_value)
            }
        };
        res
    }

    /// Builds hardware `BLAS`es + `TLAS` over `meshes`/`instances` and dispatches the unified
    /// `csEvaluateWaveFieldProbes` (`VK_KHR_ray_query`) compute kernel on RT Cores (`REN-H10`, `AUD-011`).
    #[allow(clippy::too_many_lines)]
    pub(crate) fn evaluate_wave_field_probes(
        &mut self,
        spirv_bytes: &[u8],
        meshes: &[crate::GpuRtMeshAsset],
        instances: &[crate::GpuRtMeshInstance],
        queries: &[monorok_rhi::GpuWaveProbeQuery],
        next_timeline_value: u64,
    ) -> Result<Vec<monorok_rhi::GpuWaveProbeResult>, RhiError> {
        let rt = self.load_rt_fns().ok_or(RhiError::BackendInitFailed)?;
        if spirv_bytes.len() % 4 != 0
            || meshes.is_empty()
            || instances.is_empty()
            || queries.is_empty()
        {
            return Err(RhiError::InvalidDescriptorSlot);
        }
        for mesh in meshes {
            if mesh.positions.len() < 3
                || mesh.indices.len() < 3
                || mesh.indices.len() % 3 != 0
                || mesh
                    .indices
                    .iter()
                    .any(|&idx| (idx as usize) >= mesh.positions.len())
            {
                return Err(RhiError::InvalidDescriptorSlot);
            }
        }
        for inst in instances {
            if (inst.mesh_index as usize) >= meshes.len() {
                return Err(RhiError::InvalidDescriptorSlot);
            }
        }

        let mut packed_vertices: Vec<GpuRtPackedVertex> = Vec::new();
        let mut packed_triangles: Vec<[u32; 4]> = Vec::new();
        let mut blas_handles: Vec<VkAccelerationStructureKHR> = Vec::with_capacity(meshes.len());
        let mut mesh_bda_allocs: Vec<(VkBuffer, VkDeviceMemory)> =
            Vec::with_capacity(meshes.len() * 3);
        let mut mesh_addrs_and_first_tri: Vec<(u64, u32)> = Vec::with_capacity(meshes.len());

        for mesh in meshes {
            let first_vtx = packed_vertices.len() as u32;
            let first_tri = packed_triangles.len() as u32;
            for (vi, &pos) in mesh.positions.iter().enumerate() {
                let nrm = mesh.normals.get(vi).copied().unwrap_or([0.0, 1.0, 0.0]);
                let uv = mesh.uvs.get(vi).copied().unwrap_or([0.0, 0.0]);
                packed_vertices.push(GpuRtPackedVertex {
                    position: pos,
                    u: uv[0],
                    normal: nrm,
                    v: uv[1],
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
            // SAFETY: `mesh.positions` and `mesh.indices` are contiguous `#[repr(C)]` POD slices.
            let (vtx_bytes, idx_bytes) = unsafe {
                (
                    std::slice::from_raw_parts(
                        mesh.positions.as_ptr().cast::<u8>(),
                        std::mem::size_of_val(mesh.positions.as_slice()),
                    ),
                    std::slice::from_raw_parts(
                        mesh.indices.as_ptr().cast::<u8>(),
                        std::mem::size_of_val(mesh.indices.as_slice()),
                    ),
                )
            };
            let (vtx_buf, vtx_mem, vtx_addr) = self.create_bda_buffer(
                &rt,
                vtx_bytes.len() as u64,
                VK_BUFFER_USAGE_AS_BUILD_INPUT_READ_ONLY_BIT_KHR,
                Some(vtx_bytes),
            )?;
            let (idx_buf, idx_mem, idx_addr) = self.create_bda_buffer(
                &rt,
                idx_bytes.len() as u64,
                VK_BUFFER_USAGE_AS_BUILD_INPUT_READ_ONLY_BIT_KHR,
                Some(idx_bytes),
            )?;
            let blas_geom = VkAsGeometryKHR {
                s_type: STYPE_AS_GEOMETRY_KHR,
                p_next: null(),
                geometry_type: VK_GEOMETRY_TYPE_TRIANGLES_KHR,
                geometry: VkAsGeometryDataKHR {
                    triangles: VkAsGeometryTrianglesDataKHR {
                        s_type: STYPE_AS_GEOMETRY_TRIANGLES_DATA_KHR,
                        p_next: null(),
                        vertex_format: VK_FORMAT_R32G32B32_SFLOAT,
                        vertex_data: vtx_addr,
                        vertex_stride: 12,
                        max_vertex: (mesh.positions.len() - 1) as u32,
                        index_type: VK_INDEX_TYPE_UINT32,
                        index_data: idx_addr,
                        transform_data: 0,
                    },
                },
                flags: VK_GEOMETRY_OPAQUE_BIT_KHR,
            };
            let (blas, blas_buf, blas_mem, blas_addr) = self.build_single_as(
                &rt,
                VK_AS_TYPE_BOTTOM_LEVEL_KHR,
                &blas_geom,
                (mesh.indices.len() / 3) as u32,
            )?;
            blas_handles.push(blas);
            mesh_bda_allocs.push((blas_buf, blas_mem));
            mesh_bda_allocs.push((idx_buf, idx_mem));
            mesh_bda_allocs.push((vtx_buf, vtx_mem));
            mesh_addrs_and_first_tri.push((blas_addr, first_tri));
        }

        let mut vk_instances = Vec::with_capacity(instances.len());
        let mut instance_metas = Vec::with_capacity(instances.len());
        for (inst_slot, inst) in instances.iter().enumerate() {
            let (blas_addr, first_triangle) = mesh_addrs_and_first_tri[inst.mesh_index as usize];
            let (normal_row0, normal_row1, normal_row2) =
                inverse_transpose_3x3_rows(inst.transform_3x4);
            vk_instances.push(VkAsInstanceKHR {
                transform: inst.transform_3x4,
                instance_custom_index_and_mask: 0xFF00_0000 | ((inst_slot as u32) & 0x00FF_FFFF),
                instance_sbt_offset_and_flags:
                    VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR << 24,
                acceleration_structure_reference: blas_addr,
            });
            instance_metas.push(GpuRtInstanceMeta {
                normal_row0,
                normal_row1,
                normal_row2,
                first_triangle,
                material_index: inst.material_index,
                selection_id: inst.custom_id,
                pad0: 0,
            });
        }

        // SAFETY: `vk_instances` is a contiguous `#[repr(C)]` slice of 64-byte `VkAsInstanceKHR` structs.
        let inst_bytes = unsafe {
            std::slice::from_raw_parts(
                vk_instances.as_ptr().cast::<u8>(),
                vk_instances.len() * size_of::<VkAsInstanceKHR>(),
            )
        };
        let (inst_buf, inst_mem, inst_addr) = self.create_bda_buffer(
            &rt,
            inst_bytes.len() as u64,
            VK_BUFFER_USAGE_AS_BUILD_INPUT_READ_ONLY_BIT_KHR,
            Some(inst_bytes),
        )?;
        let tlas_geom = VkAsGeometryKHR {
            s_type: STYPE_AS_GEOMETRY_KHR,
            p_next: null(),
            geometry_type: VK_GEOMETRY_TYPE_INSTANCES_KHR,
            geometry: VkAsGeometryDataKHR {
                instances: VkAsGeometryInstancesDataKHR {
                    s_type: STYPE_AS_GEOMETRY_INSTANCES_DATA_KHR,
                    p_next: null(),
                    array_of_pointers: 0,
                    data: inst_addr,
                },
            },
            flags: VK_GEOMETRY_OPAQUE_BIT_KHR,
        };
        let (tlas, tlas_buf, tlas_mem, _) = self.build_single_as(
            &rt,
            VK_AS_TYPE_TOP_LEVEL_KHR,
            &tlas_geom,
            vk_instances.len() as u32,
        )?;

        // SAFETY: `queries`, `packed_vertices`, `packed_triangles`, and `instance_metas` are `#[repr(C, align(16))]` POD slices.
        let (q_ssbo, verts_ssbo, tris_ssbo, metas_ssbo) = unsafe {
            (
                std::slice::from_raw_parts(
                    queries.as_ptr().cast::<u8>(),
                    std::mem::size_of_val(queries),
                ),
                std::slice::from_raw_parts(
                    packed_vertices.as_ptr().cast::<u8>(),
                    std::mem::size_of_val(packed_vertices.as_slice()),
                ),
                std::slice::from_raw_parts(
                    packed_triangles.as_ptr().cast::<u8>(),
                    std::mem::size_of_val(packed_triangles.as_slice()),
                ),
                std::slice::from_raw_parts(
                    instance_metas.as_ptr().cast::<u8>(),
                    std::mem::size_of_val(instance_metas.as_slice()),
                ),
            )
        };

        let out_words_res = self.dispatch_ray_query_compute_multi(
            spirv_bytes,
            "csEvaluateWaveFieldProbes",
            tlas,
            &[q_ssbo, verts_ssbo, tris_ssbo, metas_ssbo],
            (queries.len() * 16) as u32,
            next_timeline_value,
        );

        // SAFETY: Drains GPU idle and releases temporary TLAS, BLASes, and BDA buffers.
        unsafe {
            let _ = (self.dev_fns.device_wait_idle)(self.device);
            (rt.destroy_as)(self.device, tlas, null());
            for blas in blas_handles {
                (rt.destroy_as)(self.device, blas, null());
            }
            for (b, m) in [(tlas_buf, tlas_mem), (inst_buf, inst_mem)]
                .into_iter()
                .chain(mesh_bda_allocs)
            {
                (self.dev_fns.destroy_buffer)(self.device, b, null());
                (self.dev_fns.free_memory)(self.device, m, null());
            }
        }

        let words = out_words_res?;
        let mut results = Vec::with_capacity(queries.len());
        for chunk in words.chunks_exact(16) {
            let mut arr = [0u32; 16];
            arr.copy_from_slice(chunk);
            results.push(monorok_rhi::GpuWaveProbeResult::from_u32_words(&arr));
        }
        Ok(results)
    }
}
