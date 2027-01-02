use std::ffi::{c_void, CString};
use std::mem::size_of;
use std::ptr::{addr_of, addr_of_mut, copy_nonoverlapping, null, null_mut};

use monorok_rhi::RhiError;

use crate::vk_hal::imp::{
    VkBuffer, VkCommandBufferBeginInfo, VkComputePipelineCreateInfo, VkDescriptorBufferInfo,
    VkDescriptorPoolCreateInfo, VkDescriptorPoolSize, VkDescriptorSetAllocateInfo,
    VkDescriptorSetLayoutBinding, VkDescriptorSetLayoutCreateInfo, VkDeviceMemory,
    VkPipelineLayoutCreateInfo, VkPipelineShaderStageCreateInfo, VkSemaphoreWaitInfo,
    VkShaderModuleCreateInfo, VkSubmitInfo, VkTimelineSemaphoreSubmitInfo, VkWriteDescriptorSet,
    STYPE_COMMAND_BUFFER_BEGIN_INFO, STYPE_COMPUTE_PIPELINE_CREATE_INFO,
    STYPE_DESCRIPTOR_POOL_CREATE_INFO, STYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
    STYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, STYPE_PIPELINE_LAYOUT_CREATE_INFO,
    STYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, STYPE_SEMAPHORE_WAIT_INFO,
    STYPE_SHADER_MODULE_CREATE_INFO, STYPE_SUBMIT_INFO, STYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO,
    STYPE_WRITE_DESCRIPTOR_SET, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
    VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
    VK_PIPELINE_BIND_POINT_COMPUTE, VK_SHADER_STAGE_COMPUTE_BIT, VK_SUCCESS,
};

#[allow(clippy::wildcard_imports)]
use super::*;

impl VulkanHardwareRuntime {
    pub(crate) fn render_hardware_rt_frame(
        &mut self,
        spirv_bytes: &[u8],
        entry_point: &str,
        view_uniform_bytes: &[u8],
        pixel_count: u32,
        instance_transforms_and_ids: &[([[f32; 4]; 3], u32)],
        next_timeline_value: u64,
    ) -> Result<Vec<u8>, RhiError> {
        let cube = canonical_faceted_cube_mesh();
        let materials = [
            crate::GpuRtMaterial {
                base_color: [0.46, 0.50, 0.56, 1.0],
                emissive: [0.0; 3],
                metallic: 0.05,
                roughness: 0.78,
                checker_scale: 0.5,
                pad0: [0.0; 2],
            },
            crate::GpuRtMaterial {
                base_color: [0.86, 0.42, 0.22, 1.0],
                emissive: [0.02, 0.01, 0.0],
                metallic: 0.18,
                roughness: 0.38,
                checker_scale: 0.0,
                pad0: [0.0; 2],
            },
        ];
        let mut scene_instances = Vec::with_capacity(1 + instance_transforms_and_ids.len());
        // Instance 0: checkerboard ground slab (`80m x 0.2m x 80m` centered at `y = -0.1`).
        scene_instances.push(crate::GpuRtMeshInstance::stationary(
            0,
            0,
            0,
            [
                [80.0, 0.0, 0.0, 0.0],
                [0.0, 0.2, 0.0, -0.1],
                [0.0, 0.0, 80.0, 0.0],
            ],
        ));
        for &(tr3x4, custom_id) in instance_transforms_and_ids {
            scene_instances.push(crate::GpuRtMeshInstance::stationary(0, 1, custom_id, tr3x4));
        }
        self.render_hardware_rt_scene(
            spirv_bytes,
            entry_point,
            view_uniform_bytes,
            pixel_count,
            &[cube],
            &materials,
            &scene_instances,
            next_timeline_value,
        )
    }

    #[allow(clippy::too_many_lines, clippy::too_many_arguments)]
    pub(crate) fn render_hardware_rt_scene(
        &mut self,
        spirv_bytes: &[u8],
        entry_point: &str,
        view_uniform_bytes: &[u8],
        pixel_count: u32,
        meshes: &[crate::GpuRtMeshAsset],
        materials: &[crate::GpuRtMaterial],
        instances: &[crate::GpuRtMeshInstance],
        next_timeline_value: u64,
    ) -> Result<Vec<u8>, RhiError> {
        let rt = self.load_rt_fns().ok_or(RhiError::BackendInitFailed)?;
        if spirv_bytes.len() % 4 != 0
            || pixel_count == 0
            || view_uniform_bytes.is_empty()
            || meshes.is_empty()
            || materials.is_empty()
            || instances.is_empty()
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
            if (inst.mesh_index as usize) >= meshes.len()
                || (inst.material_index as usize) >= materials.len()
            {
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

        // SAFETY: `packed_vertices`, `packed_triangles`, `instance_metas`, and `materials` are
        // contiguous `#[repr(C, align(16))]` POD slices with explicit padding fields.
        let (verts_ssbo, tris_ssbo, metas_ssbo, mats_ssbo) = unsafe {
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
                    instance_metas.as_ptr().cast::<u8>(),
                    std::mem::size_of_val(instance_metas.as_slice()),
                ),
                std::slice::from_raw_parts(
                    materials.as_ptr().cast::<u8>(),
                    std::mem::size_of_val(materials),
                ),
            )
        };

        let packed_res = self.dispatch_ray_query_compute_multi(
            spirv_bytes,
            entry_point,
            tlas,
            &[
                view_uniform_bytes,
                verts_ssbo,
                tris_ssbo,
                metas_ssbo,
                mats_ssbo,
            ],
            pixel_count,
            next_timeline_value,
        );

        // SAFETY: Waits for GPU idle and destroys TLAS, per-mesh BLASes, and BDA geometry/instance buffers.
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

        let packed = packed_res?;
        let mut rgba8 = Vec::with_capacity(packed.len() * 4);
        for px in packed {
            rgba8.extend_from_slice(&px.to_le_bytes());
        }
        Ok(rgba8)
    }

    pub(super) fn dispatch_ray_query_compute(
        &mut self,
        spirv_bytes: &[u8],
        entry_point: &str,
        tlas: VkAccelerationStructureKHR,
        probe_bytes: &[u8],
        probe_count: u32,
        next_timeline_value: u64,
    ) -> Result<Vec<u32>, RhiError> {
        self.dispatch_ray_query_compute_multi(
            spirv_bytes,
            entry_point,
            tlas,
            &[probe_bytes],
            probe_count,
            next_timeline_value,
        )
    }

    #[allow(clippy::too_many_lines)]
    pub(super) fn dispatch_ray_query_compute_multi(
        &mut self,
        spirv_bytes: &[u8],
        entry_point: &str,
        tlas: VkAccelerationStructureKHR,
        input_buffers: &[&[u8]],
        probe_count: u32,
        requested_timeline: u64,
    ) -> Result<Vec<u32>, RhiError> {
        let next_timeline_value = requested_timeline.max(self.last_signaled_timeline + 1);
        self.last_signaled_timeline = next_timeline_value;
        let spirv_words: Vec<u32> = spirv_bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let entry_c = CString::new(entry_point).map_err(|_| RhiError::BackendInitFailed)?;
        let out_bytes_len = u64::from(probe_count) * 4;
        let mut in_vk_bufs: Vec<(VkBuffer, VkDeviceMemory, u64)> =
            Vec::with_capacity(input_buffers.len());
        for &ib in input_buffers {
            let sz = (ib.len() as u64).max(16);
            let (b, m) =
                self.create_host_buffer(sz, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, Some(ib))?;
            in_vk_bufs.push((b, m, sz));
        }
        let init_out = vec![0xFFu8; out_bytes_len as usize];
        let (out_buf, out_mem) = self.create_host_buffer(
            out_bytes_len,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            Some(&init_out),
        )?;

        let sm_ci = VkShaderModuleCreateInfo {
            s_type: STYPE_SHADER_MODULE_CREATE_INFO,
            p_next: null(),
            flags: 0,
            code_size: spirv_words.len() * 4,
            p_code: spirv_words.as_ptr(),
        };
        let mut shader_mod = 0u64;
        // SAFETY: Valid SPIR-V bytecode word array.
        if unsafe {
            (self.dev_fns.create_shader_module)(
                self.device,
                addr_of!(sm_ci),
                null(),
                addr_of_mut!(shader_mod),
            )
        } != VK_SUCCESS
        {
            return Err(RhiError::BackendInitFailed);
        }

        // Binding 0 = TLAS, Binding 1 = input_buffers[0], Binding 2 = out_buf,
        // Bindings 3.. = input_buffers[1..] (`gVertices`, `gTriangles`, `gInstances`, `gMaterials`).
        let mut bindings = vec![
            VkDescriptorSetLayoutBinding {
                binding: 0,
                descriptor_type: VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR,
                descriptor_count: 1,
                stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
                p_immutable_samplers: null(),
            },
            VkDescriptorSetLayoutBinding {
                binding: 1,
                descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                descriptor_count: 1,
                stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
                p_immutable_samplers: null(),
            },
            VkDescriptorSetLayoutBinding {
                binding: 2,
                descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                descriptor_count: 1,
                stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
                p_immutable_samplers: null(),
            },
        ];
        for extra_idx in 1..in_vk_bufs.len() {
            bindings.push(VkDescriptorSetLayoutBinding {
                binding: (2 + extra_idx) as u32,
                descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                descriptor_count: 1,
                stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
                p_immutable_samplers: null(),
            });
        }
        let storage_desc_count = (1 + in_vk_bufs.len()) as u32;
        let dsl_ci = VkDescriptorSetLayoutCreateInfo {
            s_type: STYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            p_next: null(),
            flags: 0,
            binding_count: bindings.len() as u32,
            p_bindings: bindings.as_ptr(),
        };
        let mut dsl = 0u64;
        let mut pipe_layout = 0u64;
        let mut pipeline = 0u64;
        let mut desc_pool = 0u64;
        let mut desc_set = 0u64;
        // SAFETY: Creates descriptor layout, pipeline layout, RayQuery compute pipeline, and descriptor set.
        let cp_res = unsafe {
            let _ = (self.dev_fns.create_descriptor_set_layout)(
                self.device,
                addr_of!(dsl_ci),
                null(),
                addr_of_mut!(dsl),
            );
            let pl_ci = VkPipelineLayoutCreateInfo {
                s_type: STYPE_PIPELINE_LAYOUT_CREATE_INFO,
                p_next: null(),
                flags: 0,
                set_layout_count: 1,
                p_set_layouts: addr_of!(dsl),
                push_constant_range_count: 0,
                p_push_constant_ranges: null(),
            };
            let _ = (self.dev_fns.create_pipeline_layout)(
                self.device,
                addr_of!(pl_ci),
                null(),
                addr_of_mut!(pipe_layout),
            );
            let cp_ci = VkComputePipelineCreateInfo {
                s_type: STYPE_COMPUTE_PIPELINE_CREATE_INFO,
                p_next: null(),
                flags: 0,
                stage: VkPipelineShaderStageCreateInfo {
                    s_type: STYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                    p_next: null(),
                    flags: 0,
                    stage: VK_SHADER_STAGE_COMPUTE_BIT,
                    module: shader_mod,
                    p_name: entry_c.as_ptr(),
                    p_specialization_info: null(),
                },
                layout: pipe_layout,
                base_pipeline_handle: 0,
                base_pipeline_index: -1,
            };
            let r = (self.dev_fns.create_compute_pipelines)(
                self.device,
                0,
                1,
                addr_of!(cp_ci),
                null(),
                addr_of_mut!(pipeline),
            );
            let pool_sizes = [
                VkDescriptorPoolSize {
                    ty: VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR,
                    descriptor_count: 1,
                },
                VkDescriptorPoolSize {
                    ty: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                    descriptor_count: storage_desc_count,
                },
            ];
            let dp_ci = VkDescriptorPoolCreateInfo {
                s_type: STYPE_DESCRIPTOR_POOL_CREATE_INFO,
                p_next: null(),
                flags: 0,
                max_sets: 1,
                pool_size_count: 2,
                p_pool_sizes: pool_sizes.as_ptr(),
            };
            let _ = (self.dev_fns.create_descriptor_pool)(
                self.device,
                addr_of!(dp_ci),
                null(),
                addr_of_mut!(desc_pool),
            );
            let ds_ai = VkDescriptorSetAllocateInfo {
                s_type: STYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
                p_next: null(),
                descriptor_pool: desc_pool,
                descriptor_set_count: 1,
                p_set_layouts: addr_of!(dsl),
            };
            let _ = (self.dev_fns.allocate_descriptor_sets)(
                self.device,
                addr_of!(ds_ai),
                addr_of_mut!(desc_set),
            );
            r
        };

        let as_write_ext = VkWriteDescriptorSetAsKHR {
            s_type: STYPE_WRITE_DESC_SET_AS_KHR,
            p_next: null(),
            acceleration_structure_count: 1,
            p_acceleration_structures: addr_of!(tlas),
        };
        let in_buf_infos: Vec<VkDescriptorBufferInfo> = in_vk_bufs
            .iter()
            .map(|&(b, _, sz)| VkDescriptorBufferInfo {
                buffer: b,
                offset: 0,
                range: sz,
            })
            .collect();
        let out_info = VkDescriptorBufferInfo {
            buffer: out_buf,
            offset: 0,
            range: out_bytes_len,
        };
        let mut writes = vec![
            VkWriteDescriptorSet {
                s_type: STYPE_WRITE_DESCRIPTOR_SET,
                p_next: addr_of!(as_write_ext).cast::<c_void>(),
                dst_set: desc_set,
                dst_binding: 0,
                dst_array_element: 0,
                descriptor_count: 1,
                descriptor_type: VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR,
                p_image_info: null(),
                p_buffer_info: null(),
                p_texel_buffer_view: null(),
            },
            VkWriteDescriptorSet {
                s_type: STYPE_WRITE_DESCRIPTOR_SET,
                p_next: null(),
                dst_set: desc_set,
                dst_binding: 1,
                dst_array_element: 0,
                descriptor_count: 1,
                descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                p_image_info: null(),
                p_buffer_info: addr_of!(in_buf_infos[0]),
                p_texel_buffer_view: null(),
            },
            VkWriteDescriptorSet {
                s_type: STYPE_WRITE_DESCRIPTOR_SET,
                p_next: null(),
                dst_set: desc_set,
                dst_binding: 2,
                dst_array_element: 0,
                descriptor_count: 1,
                descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                p_image_info: null(),
                p_buffer_info: addr_of!(out_info),
                p_texel_buffer_view: null(),
            },
        ];
        for (extra_i, info) in in_buf_infos.iter().enumerate().skip(1) {
            writes.push(VkWriteDescriptorSet {
                s_type: STYPE_WRITE_DESCRIPTOR_SET,
                p_next: null(),
                dst_set: desc_set,
                dst_binding: (2 + extra_i) as u32,
                dst_array_element: 0,
                descriptor_count: 1,
                descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                p_image_info: null(),
                p_buffer_info: addr_of!(*info),
                p_texel_buffer_view: null(),
            });
        }

        let mut results = vec![0u32; probe_count as usize];
        // SAFETY: Updates TLAS + storage buffer descriptors, dispatches hardware RayQuery compute, and reads back results.
        unsafe {
            (self.dev_fns.update_descriptor_sets)(
                self.device,
                writes.len() as u32,
                writes.as_ptr(),
                0,
                null(),
            );
            if cp_res == VK_SUCCESS && pipeline != 0 {
                let _ = (self.dev_fns.reset_command_pool)(self.device, self.command_pool, 0);
                let begin = VkCommandBufferBeginInfo {
                    s_type: STYPE_COMMAND_BUFFER_BEGIN_INFO,
                    p_next: null(),
                    flags: VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
                    p_inheritance_info: null(),
                };
                let _ = (self.dev_fns.begin_command_buffer)(self.command_buffer, addr_of!(begin));
                (self.dev_fns.cmd_bind_pipeline)(
                    self.command_buffer,
                    VK_PIPELINE_BIND_POINT_COMPUTE,
                    pipeline,
                );
                (self.dev_fns.cmd_bind_descriptor_sets)(
                    self.command_buffer,
                    VK_PIPELINE_BIND_POINT_COMPUTE,
                    pipe_layout,
                    0,
                    1,
                    addr_of!(desc_set),
                    0,
                    null(),
                );
                (self.dev_fns.cmd_dispatch)(self.command_buffer, probe_count.div_ceil(64), 1, 1);
                let _ = (self.dev_fns.end_command_buffer)(self.command_buffer);

                let tl_submit = VkTimelineSemaphoreSubmitInfo {
                    s_type: STYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO,
                    p_next: null(),
                    wait_semaphore_value_count: 0,
                    p_wait_semaphore_values: null(),
                    signal_semaphore_value_count: 1,
                    p_signal_semaphore_values: addr_of!(next_timeline_value),
                };
                let submit = VkSubmitInfo {
                    s_type: STYPE_SUBMIT_INFO,
                    p_next: addr_of!(tl_submit).cast::<c_void>(),
                    wait_semaphore_count: 0,
                    p_wait_semaphores: null(),
                    p_wait_dst_stage_mask: null(),
                    command_buffer_count: 1,
                    p_command_buffers: addr_of!(self.command_buffer),
                    signal_semaphore_count: 1,
                    p_signal_semaphores: addr_of!(self.timeline_semaphore),
                };
                let _ = (self.dev_fns.queue_submit)(self.queue, 1, addr_of!(submit), 0);
                let wait = VkSemaphoreWaitInfo {
                    s_type: STYPE_SEMAPHORE_WAIT_INFO,
                    p_next: null(),
                    flags: 0,
                    semaphore_count: 1,
                    p_semaphores: addr_of!(self.timeline_semaphore),
                    p_values: addr_of!(next_timeline_value),
                };
                let _ = (self.dev_fns.wait_semaphores)(self.device, addr_of!(wait), 2_000_000_000);

                let mut mapped: *mut c_void = null_mut();
                if (self.dev_fns.map_memory)(
                    self.device,
                    out_mem,
                    0,
                    out_bytes_len,
                    0,
                    addr_of_mut!(mapped),
                ) == VK_SUCCESS
                    && !mapped.is_null()
                {
                    copy_nonoverlapping(
                        mapped.cast::<u32>(),
                        results.as_mut_ptr(),
                        probe_count as usize,
                    );
                    (self.dev_fns.unmap_memory)(self.device, out_mem);
                }
            }
            let _ = (self.dev_fns.device_wait_idle)(self.device);
            if desc_pool != 0 {
                (self.dev_fns.destroy_descriptor_pool)(self.device, desc_pool, null());
            }
            if pipeline != 0 {
                (self.dev_fns.destroy_pipeline)(self.device, pipeline, null());
            }
            if pipe_layout != 0 {
                (self.dev_fns.destroy_pipeline_layout)(self.device, pipe_layout, null());
            }
            if dsl != 0 {
                (self.dev_fns.destroy_descriptor_set_layout)(self.device, dsl, null());
            }
            if shader_mod != 0 {
                (self.dev_fns.destroy_shader_module)(self.device, shader_mod, null());
            }
            for (b, m, _) in in_vk_bufs {
                (self.dev_fns.destroy_buffer)(self.device, b, null());
                (self.dev_fns.free_memory)(self.device, m, null());
            }
            (self.dev_fns.destroy_buffer)(self.device, out_buf, null());
            (self.dev_fns.free_memory)(self.device, out_mem, null());
        }
        if cp_res != VK_SUCCESS {
            return Err(RhiError::BackendInitFailed);
        }
        Ok(results)
    }
}
