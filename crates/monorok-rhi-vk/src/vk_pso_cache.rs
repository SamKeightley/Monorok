//! Vulkan 1.3 Slang SPIR-V compute pipeline compilation and cached PSO handle management (`GPU-011`).

use std::ffi::CString;
use std::ptr::{addr_of, addr_of_mut, null};

use monorok_rhi::RhiError;

use crate::vk_hal::imp::{
    VkComputePipelineCreateInfo, VkDescriptorSetLayout, VkDescriptorSetLayoutBinding,
    VkDescriptorSetLayoutCreateInfo, VkPipeline, VkPipelineLayout, VkPipelineLayoutCreateInfo,
    VkPipelineShaderStageCreateInfo, VkShaderModule, VkShaderModuleCreateInfo,
    VulkanHardwareRuntime, STYPE_COMPUTE_PIPELINE_CREATE_INFO,
    STYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, STYPE_PIPELINE_LAYOUT_CREATE_INFO,
    STYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, STYPE_SHADER_MODULE_CREATE_INFO,
    VK_SHADER_STAGE_COMPUTE_BIT, VK_SUCCESS,
};

pub(crate) struct CachedComputePso {
    pub(crate) shader_mod: VkShaderModule,
    pub(crate) dsl: VkDescriptorSetLayout,
    pub(crate) pipe_layout: VkPipelineLayout,
    pub(crate) pipeline: VkPipeline,
}

pub(crate) fn compile_cached_pso(
    hw: &VulkanHardwareRuntime,
    spirv_bytes: &[u8],
    entry_point: &str,
    bindings: &[VkDescriptorSetLayoutBinding],
) -> Result<CachedComputePso, RhiError> {
    if spirv_bytes.is_empty() || spirv_bytes.len() % 4 != 0 {
        return Err(RhiError::InvalidDescriptorSlot);
    }
    let words: Vec<u32> = spirv_bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let entry_c = CString::new(entry_point).map_err(|_| RhiError::BackendInitFailed)?;

    let sm_ci = VkShaderModuleCreateInfo {
        s_type: STYPE_SHADER_MODULE_CREATE_INFO,
        p_next: null(),
        flags: 0,
        code_size: words.len() * 4,
        p_code: words.as_ptr(),
    };
    let mut shader_mod: VkShaderModule = 0;
    let mut dsl: VkDescriptorSetLayout = 0;
    let mut pipe_layout: VkPipelineLayout = 0;
    let mut pipeline: VkPipeline = 0;

    // SAFETY: Compiles and caches persistent `VkShaderModule` + `VkComputePipeline` on `hw.device`.
    unsafe {
        if (hw.dev_fns.create_shader_module)(
            hw.device,
            addr_of!(sm_ci),
            null(),
            addr_of_mut!(shader_mod),
        ) != VK_SUCCESS
        {
            return Err(RhiError::BackendInitFailed);
        }
        let dsl_ci = VkDescriptorSetLayoutCreateInfo {
            s_type: STYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            p_next: null(),
            flags: 0,
            binding_count: bindings.len() as u32,
            p_bindings: bindings.as_ptr(),
        };
        let _ = (hw.dev_fns.create_descriptor_set_layout)(
            hw.device,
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
        let _ = (hw.dev_fns.create_pipeline_layout)(
            hw.device,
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
        if (hw.dev_fns.create_compute_pipelines)(
            hw.device,
            0,
            1,
            addr_of!(cp_ci),
            null(),
            addr_of_mut!(pipeline),
        ) != VK_SUCCESS
            || pipeline == 0
        {
            if pipe_layout != 0 {
                (hw.dev_fns.destroy_pipeline_layout)(hw.device, pipe_layout, null());
            }
            if dsl != 0 {
                (hw.dev_fns.destroy_descriptor_set_layout)(hw.device, dsl, null());
            }
            (hw.dev_fns.destroy_shader_module)(hw.device, shader_mod, null());
            return Err(RhiError::BackendInitFailed);
        }
    }

    Ok(CachedComputePso {
        shader_mod,
        dsl,
        pipe_layout,
        pipeline,
    })
}
