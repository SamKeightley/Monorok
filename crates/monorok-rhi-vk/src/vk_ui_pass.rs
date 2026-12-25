//! Standalone Vulkan 1.3 GPU UI quad & 3-channel MSDF glyph composite pass (`ui_msdf_composite.slang`).

use std::ffi::c_void;
use std::ptr::{addr_of, addr_of_mut, copy_nonoverlapping, null, null_mut};
use std::sync::{Arc, Mutex};

use monorok_rhi::RhiError;

use crate::vk_atlas::upload_rgba8_sampled_atlas;
use crate::vk_hal::imp::{
    VkCommandBufferBeginInfo, VkDescriptorBufferInfo, VkDescriptorImageInfo,
    VkDescriptorPoolCreateInfo, VkDescriptorPoolSize, VkDescriptorSetAllocateInfo,
    VkDescriptorSetLayoutBinding, VkSemaphoreWaitInfo, VkSubmitInfo, VkTimelineSemaphoreSubmitInfo,
    VkWriteDescriptorSet, VulkanHardwareRuntime, STYPE_COMMAND_BUFFER_BEGIN_INFO,
    STYPE_DESCRIPTOR_POOL_CREATE_INFO, STYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
    STYPE_SEMAPHORE_WAIT_INFO, STYPE_SUBMIT_INFO, STYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO,
    STYPE_WRITE_DESCRIPTOR_SET, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
    VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
    VK_DESCRIPTOR_TYPE_SAMPLER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_BIND_POINT_COMPUTE,
    VK_SHADER_STAGE_COMPUTE_BIT, VK_SUCCESS,
};
use crate::vk_pso_cache::compile_cached_pso;

/// Executes `shaders/ui_msdf_composite.slang` (`csCompositeUiAndMsdf`) on the live Vulkan 1.3 GPU,
/// compositing rounded/bordered UI quads and 3-channel MSDF vector glyphs onto `target_rgba8`.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub(crate) fn execute_gpu_ui_msdf_pass_impl(
    hw_arc: &Arc<Mutex<VulkanHardwareRuntime>>,
    spirv_bytes: &[u8],
    entry_point: &str,
    width: u32,
    height: u32,
    atlas_w: u32,
    atlas_h: u32,
    atlas_rgba8: &[u8],
    uniforms_bytes: &[u8],
    quads_bytes: &[u8],
    glyphs_bytes: &[u8],
    target_rgba8: &mut [u8],
) -> Result<(), RhiError> {
    let pixel_count = width.saturating_mul(height);
    let target_len = (pixel_count as usize) * 4;
    if pixel_count == 0 || uniforms_bytes.len() < 16 || target_rgba8.len() < target_len {
        return Err(RhiError::InvalidDescriptorSlot);
    }

    let bindings = [
        VkDescriptorSetLayoutBinding {
            binding: 0,
            descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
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
        VkDescriptorSetLayoutBinding {
            binding: 5,
            descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            descriptor_count: 1,
            stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
            p_immutable_samplers: null(),
        },
    ];

    let mut guard = hw_arc.lock().map_err(|_| RhiError::BackendInitFailed)?;
    let pso = compile_cached_pso(&guard, spirv_bytes, entry_point, &bindings)?;
    let (atlas_img, atlas_mem, atlas_view, atlas_sampler) =
        upload_rgba8_sampled_atlas(&guard, atlas_w, atlas_h, atlas_rgba8)?;

    let dummy64 = [0u8; 64];
    let q_slice = if quads_bytes.is_empty() {
        &dummy64[..]
    } else {
        quads_bytes
    };
    let g_slice = if glyphs_bytes.is_empty() {
        &dummy64[..]
    } else {
        glyphs_bytes
    };

    let (u_buf, u_mem) = guard.create_host_buffer(
        uniforms_bytes.len() as u64,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        Some(uniforms_bytes),
    )?;
    let (q_buf, q_mem) = guard.create_host_buffer(
        q_slice.len() as u64,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        Some(q_slice),
    )?;
    let (g_buf, g_mem) = guard.create_host_buffer(
        g_slice.len() as u64,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        Some(g_slice),
    )?;
    let (t_buf, t_mem) = guard.create_host_buffer(
        target_len as u64,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        Some(&target_rgba8[..target_len]),
    )?;

    let sig_val = guard.last_signaled_timeline + 1;
    guard.last_signaled_timeline = sig_val;

    // SAFETY: Allocates descriptor set, binds storage buffers + MSDF atlas + sampler, dispatches
    // `csCompositeUiAndMsdf`, synchronizes via timeline semaphore, reads back `target_rgba8`, and cleans up.
    unsafe {
        let pool_sizes = [
            VkDescriptorPoolSize {
                ty: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                descriptor_count: 4,
            },
            VkDescriptorPoolSize {
                ty: VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                descriptor_count: 1,
            },
            VkDescriptorPoolSize {
                ty: VK_DESCRIPTOR_TYPE_SAMPLER,
                descriptor_count: 1,
            },
        ];
        let pool_ci = VkDescriptorPoolCreateInfo {
            s_type: STYPE_DESCRIPTOR_POOL_CREATE_INFO,
            p_next: null(),
            flags: 0,
            max_sets: 1,
            pool_size_count: pool_sizes.len() as u32,
            p_pool_sizes: pool_sizes.as_ptr(),
        };
        let mut desc_pool = 0u64;
        let _ = (guard.dev_fns.create_descriptor_pool)(
            guard.device,
            addr_of!(pool_ci),
            null(),
            addr_of_mut!(desc_pool),
        );
        let mut desc_set = 0u64;
        let alloc_ci = VkDescriptorSetAllocateInfo {
            s_type: STYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            p_next: null(),
            descriptor_pool: desc_pool,
            descriptor_set_count: 1,
            p_set_layouts: addr_of!(pso.dsl),
        };
        let _ = (guard.dev_fns.allocate_descriptor_sets)(
            guard.device,
            addr_of!(alloc_ci),
            addr_of_mut!(desc_set),
        );

        let b_u = VkDescriptorBufferInfo {
            buffer: u_buf,
            offset: 0,
            range: uniforms_bytes.len() as u64,
        };
        let b_q = VkDescriptorBufferInfo {
            buffer: q_buf,
            offset: 0,
            range: q_slice.len() as u64,
        };
        let b_g = VkDescriptorBufferInfo {
            buffer: g_buf,
            offset: 0,
            range: g_slice.len() as u64,
        };
        let b_t = VkDescriptorBufferInfo {
            buffer: t_buf,
            offset: 0,
            range: target_len as u64,
        };
        let img_info = VkDescriptorImageInfo {
            sampler: 0,
            image_view: atlas_view,
            image_layout: VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        };
        let samp_info = VkDescriptorImageInfo {
            sampler: atlas_sampler,
            image_view: 0,
            image_layout: 0,
        };

        let writes = [
            VkWriteDescriptorSet {
                s_type: STYPE_WRITE_DESCRIPTOR_SET,
                p_next: null(),
                dst_set: desc_set,
                dst_binding: 0,
                dst_array_element: 0,
                descriptor_count: 1,
                descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                p_image_info: null(),
                p_buffer_info: addr_of!(b_u),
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
                p_buffer_info: addr_of!(b_q),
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
                p_buffer_info: addr_of!(b_g),
                p_texel_buffer_view: null(),
            },
            VkWriteDescriptorSet {
                s_type: STYPE_WRITE_DESCRIPTOR_SET,
                p_next: null(),
                dst_set: desc_set,
                dst_binding: 3,
                dst_array_element: 0,
                descriptor_count: 1,
                descriptor_type: VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                p_image_info: addr_of!(img_info).cast::<c_void>(),
                p_buffer_info: null(),
                p_texel_buffer_view: null(),
            },
            VkWriteDescriptorSet {
                s_type: STYPE_WRITE_DESCRIPTOR_SET,
                p_next: null(),
                dst_set: desc_set,
                dst_binding: 4,
                dst_array_element: 0,
                descriptor_count: 1,
                descriptor_type: VK_DESCRIPTOR_TYPE_SAMPLER,
                p_image_info: addr_of!(samp_info).cast::<c_void>(),
                p_buffer_info: null(),
                p_texel_buffer_view: null(),
            },
            VkWriteDescriptorSet {
                s_type: STYPE_WRITE_DESCRIPTOR_SET,
                p_next: null(),
                dst_set: desc_set,
                dst_binding: 5,
                dst_array_element: 0,
                descriptor_count: 1,
                descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                p_image_info: null(),
                p_buffer_info: addr_of!(b_t),
                p_texel_buffer_view: null(),
            },
        ];
        (guard.dev_fns.update_descriptor_sets)(
            guard.device,
            writes.len() as u32,
            writes.as_ptr(),
            0,
            null(),
        );

        let _ = (guard.dev_fns.reset_command_pool)(guard.device, guard.command_pool, 0);
        let begin = VkCommandBufferBeginInfo {
            s_type: STYPE_COMMAND_BUFFER_BEGIN_INFO,
            p_next: null(),
            flags: VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
            p_inheritance_info: null(),
        };
        let _ = (guard.dev_fns.begin_command_buffer)(guard.command_buffer, addr_of!(begin));
        (guard.dev_fns.cmd_bind_pipeline)(
            guard.command_buffer,
            VK_PIPELINE_BIND_POINT_COMPUTE,
            pso.pipeline,
        );
        (guard.dev_fns.cmd_bind_descriptor_sets)(
            guard.command_buffer,
            VK_PIPELINE_BIND_POINT_COMPUTE,
            pso.pipe_layout,
            0,
            1,
            addr_of!(desc_set),
            0,
            null(),
        );
        (guard.dev_fns.cmd_dispatch)(guard.command_buffer, pixel_count.div_ceil(64), 1, 1);
        let _ = (guard.dev_fns.end_command_buffer)(guard.command_buffer);

        let tl_submit = VkTimelineSemaphoreSubmitInfo {
            s_type: STYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO,
            p_next: null(),
            wait_semaphore_value_count: 0,
            p_wait_semaphore_values: null(),
            signal_semaphore_value_count: 1,
            p_signal_semaphore_values: addr_of!(sig_val),
        };
        let submit = VkSubmitInfo {
            s_type: STYPE_SUBMIT_INFO,
            p_next: addr_of!(tl_submit).cast::<c_void>(),
            wait_semaphore_count: 0,
            p_wait_semaphores: null(),
            p_wait_dst_stage_mask: null(),
            command_buffer_count: 1,
            p_command_buffers: addr_of!(guard.command_buffer),
            signal_semaphore_count: 1,
            p_signal_semaphores: addr_of!(guard.timeline_semaphore),
        };
        let _ = (guard.dev_fns.queue_submit)(guard.queue, 1, addr_of!(submit), 0);
        let wait = VkSemaphoreWaitInfo {
            s_type: STYPE_SEMAPHORE_WAIT_INFO,
            p_next: null(),
            flags: 0,
            semaphore_count: 1,
            p_semaphores: addr_of!(guard.timeline_semaphore),
            p_values: addr_of!(sig_val),
        };
        let _ = (guard.dev_fns.wait_semaphores)(guard.device, addr_of!(wait), 2_000_000_000);

        let mut mapped: *mut c_void = null_mut();
        if (guard.dev_fns.map_memory)(
            guard.device,
            t_mem,
            0,
            target_len as u64,
            0,
            addr_of_mut!(mapped),
        ) == VK_SUCCESS
            && !mapped.is_null()
        {
            copy_nonoverlapping(mapped.cast::<u8>(), target_rgba8.as_mut_ptr(), target_len);
            (guard.dev_fns.unmap_memory)(guard.device, t_mem);
        }

        let _ = (guard.dev_fns.device_wait_idle)(guard.device);
        (guard.dev_fns.destroy_descriptor_pool)(guard.device, desc_pool, null());
        (guard.dev_fns.destroy_pipeline)(guard.device, pso.pipeline, null());
        (guard.dev_fns.destroy_pipeline_layout)(guard.device, pso.pipe_layout, null());
        (guard.dev_fns.destroy_descriptor_set_layout)(guard.device, pso.dsl, null());
        (guard.dev_fns.destroy_shader_module)(guard.device, pso.shader_mod, null());
        (guard.dev_fns.destroy_sampler)(guard.device, atlas_sampler, null());
        (guard.dev_fns.destroy_image_view)(guard.device, atlas_view, null());
        (guard.dev_fns.destroy_image)(guard.device, atlas_img, null());
        (guard.dev_fns.free_memory)(guard.device, atlas_mem, null());
        for (b, m) in [
            (u_buf, u_mem),
            (q_buf, q_mem),
            (g_buf, g_mem),
            (t_buf, t_mem),
        ] {
            (guard.dev_fns.destroy_buffer)(guard.device, b, null());
            (guard.dev_fns.free_memory)(guard.device, m, null());
        }
    }
    drop(guard);
    Ok(())
}
