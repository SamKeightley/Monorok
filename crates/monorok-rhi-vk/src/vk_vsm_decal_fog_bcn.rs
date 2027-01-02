//! Vulkan 1.3 GPU Compute `BC1`/`BC7`/`BC6H` Block Compressor, 4-Cascade Paged Virtual Shadow Maps
//! (`VSM`), Oriented Bounding-Box `DBuffer` Projected Decals, and Temporal `80×45×48` 3D Froxel
//! Volumetric Fog (`SPEC.md AST-003, REN-M06, REN-M09, REN-H07`).

use std::ffi::c_void;
use std::mem::size_of;
use std::ptr::{addr_of, addr_of_mut, copy_nonoverlapping, null};

use monorok_rhi::{
    CompressedTextureAsset, CompressedTextureFormat, CompressedTextureMip, GpuDecalCmd,
    GpuFogVolume, GpuFrameUniforms, GpuPunctualLight, GpuVsmCascadeDesc, RhiError, MAX_GPU_DECALS,
    MAX_GPU_FOG_VOLUMES, VSM_CLIPMAP_CASCADES, VSM_MAX_PHYSICAL_PAGES, VSM_PHYSICAL_PAGE_PX,
};

use crate::vk_common::{compile_cached_pso, CachedComputePso};
use crate::vk_hal::imp::{
    VkBuffer, VkBufferCopy, VkCommandBuffer, VkCommandBufferBeginInfo, VkDescriptorBufferInfo,
    VkDescriptorImageInfo, VkDescriptorPool, VkDescriptorPoolCreateInfo, VkDescriptorPoolSize,
    VkDescriptorSet, VkDescriptorSetAllocateInfo, VkDescriptorSetLayoutBinding, VkDeviceMemory,
    VkImageView, VkMemoryBarrier, VkSampler, VkSubmitInfo, VkWriteDescriptorSet,
    VulkanHardwareRuntime, STYPE_COMMAND_BUFFER_BEGIN_INFO, STYPE_DESCRIPTOR_POOL_CREATE_INFO,
    STYPE_DESCRIPTOR_SET_ALLOCATE_INFO, STYPE_MEMORY_BARRIER, STYPE_SUBMIT_INFO,
    STYPE_WRITE_DESCRIPTOR_SET, VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_SHADER_WRITE_BIT,
    VK_ACCESS_TRANSFER_WRITE_BIT, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
    VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, VK_DESCRIPTOR_TYPE_SAMPLER,
    VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
    VK_PIPELINE_BIND_POINT_COMPUTE, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
    VK_PIPELINE_STAGE_TRANSFER_BIT, VK_SHADER_STAGE_COMPUTE_BIT, VK_SUCCESS,
};
use crate::vk_rt::VK_BUFFER_USAGE_TRANSFER_SRC_BIT;

const VK_ACCESS_TRANSFER_READ_BIT: u32 = 0x0000_0800;
const FROXEL_COUNT: u64 = 80 * 45 * 48;

fn sbo_binding(binding: u32) -> VkDescriptorSetLayoutBinding {
    VkDescriptorSetLayoutBinding {
        binding,
        descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        descriptor_count: 1,
        stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
        p_immutable_samplers: null(),
    }
}

#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct BcnCompressUniforms {
    dims_and_blocks: [u32; 4],
    params: [f32; 4],
}

/// Executes real-time GPU compute `BC1`, `BC7` Mode 6, or `BC6H_UF16` block compression on `hw`.
///
/// For `Bc1RgbaUnorm`/`Bc1RgbaSrgb`/`Bc7Unorm`/`Bc7Srgb`, `src_bytes` must contain `width * height * 4`
/// `RGBA8` bytes. For `Bc6hUfloat`, `src_bytes` must contain `width * height * 16` little-endian
/// `RGBA32F` linear HDR bytes (`[f32; 4]` per pixel).
#[allow(clippy::too_many_lines)]
pub(crate) fn execute_gpu_bcn_compress(
    hw: &VulkanHardwareRuntime,
    spirv: &[u8],
    width: u32,
    height: u32,
    src_bytes: &[u8],
    format: CompressedTextureFormat,
    hdr_scale: f32,
) -> Result<CompressedTextureAsset, RhiError> {
    if width == 0 || height == 0 || spirv.is_empty() {
        return Err(RhiError::InvalidDescriptorSlot);
    }
    let (entry, is_bc1, is_hdr) = match format {
        CompressedTextureFormat::Bc1RgbaUnorm | CompressedTextureFormat::Bc1RgbaSrgb => {
            ("csCompressRgba8ToBc1", true, false)
        }
        CompressedTextureFormat::Bc7Unorm | CompressedTextureFormat::Bc7Srgb => {
            ("csCompressRgba8ToBc7Mode6", false, false)
        }
        CompressedTextureFormat::Bc6hUfloat => ("csCompressRgba16fToBc6hUf16", false, true),
        _ => return Err(RhiError::InvalidDescriptorSlot),
    };
    let expected_src = (width as usize)
        .saturating_mul(height as usize)
        .saturating_mul(if is_hdr { 16 } else { 4 });
    if src_bytes.len() < expected_src {
        return Err(RhiError::InvalidDescriptorSlot);
    }

    let blocks_x = width.div_ceil(4);
    let blocks_y = height.div_ceil(4);
    let block_bytes = if is_bc1 { 8usize } else { 16usize };
    let out_byte_len = (blocks_x as usize) * (blocks_y as usize) * block_bytes;

    let bindings = [
        sbo_binding(0),
        sbo_binding(1),
        sbo_binding(2),
        sbo_binding(3),
        sbo_binding(4),
    ];
    let pso = compile_cached_pso(hw, spirv, entry, &bindings)?;

    let uni = BcnCompressUniforms {
        dims_and_blocks: [width, height, blocks_x, blocks_y],
        params: [hdr_scale.max(1e-4), 0.0, 0.0, 0.0],
    };
    // SAFETY: `BcnCompressUniforms` is a 32-byte `#[repr(C, align(16))]` POD struct.
    let uni_bytes = unsafe {
        std::slice::from_raw_parts(addr_of!(uni).cast::<u8>(), size_of::<BcnCompressUniforms>())
    };
    let (uni_buf, uni_mem) = hw.create_host_buffer(
        size_of::<BcnCompressUniforms>() as u64,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        Some(uni_bytes),
    )?;
    let dummy_zero = [0u8; 16];
    let (rgba8_buf, rgba8_mem) = if is_hdr {
        hw.create_host_buffer(16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, Some(&dummy_zero))?
    } else {
        hw.create_device_local_buffer(
            expected_src as u64,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            Some(&src_bytes[..expected_src]),
            false,
        )?
    };
    let (hdr_buf, hdr_mem) = if is_hdr {
        hw.create_device_local_buffer(
            expected_src as u64,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            Some(&src_bytes[..expected_src]),
            false,
        )?
    } else {
        hw.create_host_buffer(16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, Some(&dummy_zero))?
    };
    let (out_bc1_buf, out_bc1_mem) = hw.create_device_local_buffer(
        if is_bc1 { out_byte_len as u64 } else { 16 },
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        None,
        false,
    )?;
    let (out_bc128_buf, out_bc128_mem) = hw.create_device_local_buffer(
        if is_bc1 { 16 } else { out_byte_len as u64 },
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        None,
        false,
    )?;
    let (rb_buf, rb_mem) =
        hw.create_host_buffer(out_byte_len as u64, VK_BUFFER_USAGE_TRANSFER_DST_BIT, None)?;

    let mut desc_pool: VkDescriptorPool = 0;
    let mut desc_set: VkDescriptorSet = 0;
    let mut out_bytes = vec![0u8; out_byte_len];

    // SAFETY: Allocates temporary descriptor set, dispatches 1-pass GPU block compression, copies
    // compressed blocks into `rb_buf`, waits for completion, reads back, and destroys temporaries.
    let status = unsafe {
        let pool_sz = VkDescriptorPoolSize {
            ty: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            descriptor_count: 5,
        };
        let dp_ci = VkDescriptorPoolCreateInfo {
            s_type: STYPE_DESCRIPTOR_POOL_CREATE_INFO,
            p_next: null(),
            flags: 0,
            max_sets: 1,
            pool_size_count: 1,
            p_pool_sizes: addr_of!(pool_sz),
        };
        let _ = (hw.dev_fns.create_descriptor_pool)(
            hw.device,
            addr_of!(dp_ci),
            null(),
            addr_of_mut!(desc_pool),
        );
        let ds_ai = VkDescriptorSetAllocateInfo {
            s_type: STYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            p_next: null(),
            descriptor_pool: desc_pool,
            descriptor_set_count: 1,
            p_set_layouts: addr_of!(pso.dsl),
        };
        let _ = (hw.dev_fns.allocate_descriptor_sets)(
            hw.device,
            addr_of!(ds_ai),
            addr_of_mut!(desc_set),
        );

        let b0 = VkDescriptorBufferInfo {
            buffer: uni_buf,
            offset: 0,
            range: size_of::<BcnCompressUniforms>() as u64,
        };
        let b1 = VkDescriptorBufferInfo {
            buffer: rgba8_buf,
            offset: 0,
            range: if is_hdr { 16 } else { expected_src as u64 },
        };
        let b2 = VkDescriptorBufferInfo {
            buffer: hdr_buf,
            offset: 0,
            range: if is_hdr { expected_src as u64 } else { 16 },
        };
        let b3 = VkDescriptorBufferInfo {
            buffer: out_bc1_buf,
            offset: 0,
            range: if is_bc1 { out_byte_len as u64 } else { 16 },
        };
        let b4 = VkDescriptorBufferInfo {
            buffer: out_bc128_buf,
            offset: 0,
            range: if is_bc1 { 16 } else { out_byte_len as u64 },
        };
        let sbo_w = |binding: u32, bi: *const VkDescriptorBufferInfo| VkWriteDescriptorSet {
            s_type: STYPE_WRITE_DESCRIPTOR_SET,
            p_next: null(),
            dst_set: desc_set,
            dst_binding: binding,
            dst_array_element: 0,
            descriptor_count: 1,
            descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            p_image_info: null(),
            p_buffer_info: bi,
            p_texel_buffer_view: null(),
        };
        let writes = [
            sbo_w(0, addr_of!(b0)),
            sbo_w(1, addr_of!(b1)),
            sbo_w(2, addr_of!(b2)),
            sbo_w(3, addr_of!(b3)),
            sbo_w(4, addr_of!(b4)),
        ];
        (hw.dev_fns.update_descriptor_sets)(
            hw.device,
            writes.len() as u32,
            writes.as_ptr(),
            0,
            null(),
        );

        let _ = (hw.dev_fns.reset_command_pool)(hw.device, hw.command_pool, 0);
        let begin = VkCommandBufferBeginInfo {
            s_type: STYPE_COMMAND_BUFFER_BEGIN_INFO,
            p_next: null(),
            flags: VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
            p_inheritance_info: null(),
        };
        let _ = (hw.dev_fns.begin_command_buffer)(hw.command_buffer, addr_of!(begin));
        (hw.dev_fns.cmd_bind_pipeline)(
            hw.command_buffer,
            VK_PIPELINE_BIND_POINT_COMPUTE,
            pso.pipeline,
        );
        (hw.dev_fns.cmd_bind_descriptor_sets)(
            hw.command_buffer,
            VK_PIPELINE_BIND_POINT_COMPUTE,
            pso.pipe_layout,
            0,
            1,
            addr_of!(desc_set),
            0,
            null(),
        );
        (hw.dev_fns.cmd_dispatch)(
            hw.command_buffer,
            blocks_x.div_ceil(8),
            blocks_y.div_ceil(8),
            1,
        );

        let to_copy = VkMemoryBarrier {
            s_type: STYPE_MEMORY_BARRIER,
            p_next: null(),
            src_access_mask: VK_ACCESS_SHADER_WRITE_BIT,
            dst_access_mask: VK_ACCESS_TRANSFER_READ_BIT,
        };
        (hw.dev_fns.cmd_pipeline_barrier)(
            hw.command_buffer,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_PIPELINE_STAGE_TRANSFER_BIT,
            0,
            1,
            addr_of!(to_copy).cast::<c_void>(),
            0,
            null(),
            0,
            null(),
        );
        let region = VkBufferCopy {
            src_offset: 0,
            dst_offset: 0,
            size: out_byte_len as u64,
        };
        (hw.dev_fns.cmd_copy_buffer)(
            hw.command_buffer,
            if is_bc1 { out_bc1_buf } else { out_bc128_buf },
            rb_buf,
            1,
            addr_of!(region),
        );
        let _ = (hw.dev_fns.end_command_buffer)(hw.command_buffer);

        let submit = VkSubmitInfo {
            s_type: STYPE_SUBMIT_INFO,
            p_next: null(),
            wait_semaphore_count: 0,
            p_wait_semaphores: null(),
            p_wait_dst_stage_mask: null(),
            command_buffer_count: 1,
            p_command_buffers: addr_of!(hw.command_buffer),
            signal_semaphore_count: 0,
            p_signal_semaphores: null(),
        };
        let sub_res = (hw.dev_fns.queue_submit)(hw.queue, 1, addr_of!(submit), 0);
        let wait_res = (hw.dev_fns.queue_wait_idle)(hw.queue);
        if sub_res == VK_SUCCESS && wait_res == VK_SUCCESS {
            let mut mapped: *mut c_void = std::ptr::null_mut();
            if (hw.dev_fns.map_memory)(
                hw.device,
                rb_mem,
                0,
                out_byte_len as u64,
                0,
                addr_of_mut!(mapped),
            ) == VK_SUCCESS
                && !mapped.is_null()
            {
                copy_nonoverlapping(mapped.cast::<u8>(), out_bytes.as_mut_ptr(), out_byte_len);
                (hw.dev_fns.unmap_memory)(hw.device, rb_mem);
            }
        }

        if desc_pool != 0 {
            (hw.dev_fns.destroy_descriptor_pool)(hw.device, desc_pool, null());
        }
        (hw.dev_fns.destroy_pipeline)(hw.device, pso.pipeline, null());
        (hw.dev_fns.destroy_pipeline_layout)(hw.device, pso.pipe_layout, null());
        (hw.dev_fns.destroy_descriptor_set_layout)(hw.device, pso.dsl, null());
        (hw.dev_fns.destroy_shader_module)(hw.device, pso.shader_mod, null());
        for (b, m) in [
            (uni_buf, uni_mem),
            (rgba8_buf, rgba8_mem),
            (hdr_buf, hdr_mem),
            (out_bc1_buf, out_bc1_mem),
            (out_bc128_buf, out_bc128_mem),
            (rb_buf, rb_mem),
        ] {
            if b != 0 {
                (hw.dev_fns.destroy_buffer)(hw.device, b, null());
            }
            if m != 0 {
                (hw.dev_fns.free_memory)(hw.device, m, null());
            }
        }
        sub_res == VK_SUCCESS && wait_res == VK_SUCCESS
    };

    if !status {
        return Err(RhiError::BackendInitFailed);
    }

    Ok(CompressedTextureAsset {
        format,
        width,
        height,
        mips: vec![CompressedTextureMip {
            width,
            height,
            bytes: out_bytes,
        }],
    })
}

// ============================================================================
// GPU Projected `DBuffer` Decals + Temporal `80×45×48` Froxel Volumetric Fog
// ============================================================================

#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct GpuDecalPassUniforms {
    cam_eye_fov: [f32; 4],
    cam_forward_aspect: [f32; 4],
    cam_right_sun_int: [f32; 4],
    cam_up_sky_int: [f32; 4],
    sun_dir_pad: [f32; 4],
    counts: [u32; 4],
}

#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct GpuFroxelUniforms {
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
const _: () = assert!(size_of::<GpuFroxelUniforms>() == 192);

#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct GpuVsmUniforms {
    cam_eye_fov: [f32; 4],
    cam_forward_aspect: [f32; 4],
    cam_right_pad: [f32; 4],
    cam_up_pad: [f32; 4],
    sun_dir_softness: [f32; 4],
    counts: [u32; 4],
    cascades: [GpuVsmCascadeDesc; VSM_CLIPMAP_CASCADES],
}

struct MappedRingUpload {
    buf: VkBuffer,
    mem: VkDeviceMemory,
    mapped: usize,
    cap: usize,
}

impl MappedRingUpload {
    fn new(hw: &VulkanHardwareRuntime, cap: usize) -> Result<Self, RhiError> {
        let sz = cap.max(64);
        let (buf, mem, mapped, _) = hw.create_persistent_mapped_buffer(
            sz as u64,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            None,
        )?;
        Ok(Self {
            buf,
            mem,
            mapped,
            cap: sz,
        })
    }

    fn write_bytes(&self, bytes: &[u8]) {
        if self.mapped == 0 || bytes.is_empty() {
            return;
        }
        let n = bytes.len().min(self.cap);
        // SAFETY: `mapped` points to `cap` bytes of persistently mapped `HOST_COHERENT` memory.
        unsafe {
            copy_nonoverlapping(bytes.as_ptr(), self.mapped as *mut u8, n);
        }
    }
}

/// Persistent GPU `VSM` + Projected `DBuffer` Decals + Temporal `80×45×48` Froxel Fog pass suite
/// attached to `VulkanModernRasterPipeline` (`REN-M06`, `REN-M09`, `REN-H07`).
pub(crate) struct VulkanModernDecalFogVsm {
    decal_pso: Option<CachedComputePso>,
    froxel_inject_pso: Option<CachedComputePso>,
    froxel_march_pso: Option<CachedComputePso>,
    froxel_comp_pso: Option<CachedComputePso>,
    vsm_psos: Option<[CachedComputePso; 5]>,
    desc_pool: VkDescriptorPool,
    decal_sets: [VkDescriptorSet; 2],
    // Indexed by `[slot_idx][froxel_parity]` so upload/light buffers stay strictly keyed by
    // frame-in-flight `slot_idx` while temporal history ping-pongs independently on `froxel_parity`.
    froxel_sets: [[VkDescriptorSet; 2]; 2],
    vsm_sets: [VkDescriptorSet; 2],
    decal_uni_up: [MappedRingUpload; 2],
    decal_cmd_up: [MappedRingUpload; 2],
    froxel_uni_up: [MappedRingUpload; 2],
    fog_vol_up: [MappedRingUpload; 2],
    vsm_uni_up: [MappedRingUpload; 2],
    froxel_hist_bufs: [(VkBuffer, VkDeviceMemory); 2],
    froxel_integ_buf: (VkBuffer, VkDeviceMemory),
    vsm_page_table_buf: (VkBuffer, VkDeviceMemory),
    vsm_phys_pool_buf: (VkBuffer, VkDeviceMemory),
    vsm_mask_buf: (VkBuffer, VkDeviceMemory),
    vsm_dummy_tris_buf: (VkBuffer, VkDeviceMemory),
    width: u32,
    height: u32,
    froxel_parity: usize,
    vsm_tri_count: u32,
    pub(crate) queued_decals: Vec<GpuDecalCmd>,
    pub(crate) queued_fog_volumes: Vec<GpuFogVolume>,
    pub(crate) vsm_enabled: bool,
}

impl VulkanModernDecalFogVsm {
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub(crate) fn create(
        hw: &VulkanHardwareRuntime,
        width: u32,
        height: u32,
        decal_spirv: Option<&[u8]>,
        froxel_spirvs: Option<&[Vec<u8>; 3]>,
        vsm_spirvs: Option<&[Vec<u8>; 5]>,
        depth_buf: VkBuffer,
        depth_size: u64,
        lights_buf_0: VkBuffer,
        lights_buf_1: VkBuffer,
        lights_cap: u64,
        pbr_atlas_view: VkImageView,
        pbr_sampler: VkSampler,
        final_rgba_buf: VkBuffer,
        final_rgba_size: u64,
    ) -> Result<Self, RhiError> {
        let decal_bindings = [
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
        ];
        let froxel_bindings = [
            sbo_binding(0),
            sbo_binding(1),
            sbo_binding(2),
            sbo_binding(3),
            sbo_binding(4),
            sbo_binding(5),
            sbo_binding(6),
            sbo_binding(7),
        ];
        let vsm_bindings = [
            sbo_binding(0),
            sbo_binding(1),
            sbo_binding(2),
            sbo_binding(3),
            sbo_binding(4),
            sbo_binding(5),
        ];

        let decal_pso = match decal_spirv {
            Some(spv) if !spv.is_empty() => Some(compile_cached_pso(
                hw,
                spv,
                "csProjectDbufferDecals",
                &decal_bindings,
            )?),
            _ => None,
        };
        let (froxel_inject_pso, froxel_march_pso, froxel_comp_pso) = match froxel_spirvs {
            Some([s0, s1, s2]) => (
                Some(compile_cached_pso(
                    hw,
                    s0,
                    "csInjectAndTemporalFroxelFog",
                    &froxel_bindings,
                )?),
                Some(compile_cached_pso(
                    hw,
                    s1,
                    "csMarchFroxelRayTransmittance",
                    &froxel_bindings,
                )?),
                Some(compile_cached_pso(
                    hw,
                    s2,
                    "csCompositeFroxelAerialPerspective",
                    &froxel_bindings,
                )?),
            ),
            None => (None, None, None),
        };
        let vsm_psos = match vsm_spirvs {
            Some([v0, v1, v2, v3, v4]) => Some([
                compile_cached_pso(hw, v0, "csResetVsmPageTable", &vsm_bindings)?,
                compile_cached_pso(hw, v1, "csMarkNeededVsmPages", &vsm_bindings)?,
                compile_cached_pso(hw, v2, "csClearAllocatedVsmPages", &vsm_bindings)?,
                compile_cached_pso(hw, v3, "csRasterVsmShadowTris", &vsm_bindings)?,
                compile_cached_pso(hw, v4, "csEvaluateVsmDirectionalMask", &vsm_bindings)?,
            ]),
            None => None,
        };

        let froxel_bytes = FROXEL_COUNT * 16;
        let froxel_a = hw.create_device_local_buffer(
            froxel_bytes,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            None,
            true,
        )?;
        let froxel_b = hw.create_device_local_buffer(
            froxel_bytes,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            None,
            true,
        )?;
        let froxel_integ = hw.create_device_local_buffer(
            froxel_bytes,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            None,
            true,
        )?;

        let vsm_pt_bytes = 4097 * 4;
        let vsm_pool_bytes = u64::from(VSM_MAX_PHYSICAL_PAGES)
            * u64::from(VSM_PHYSICAL_PAGE_PX)
            * u64::from(VSM_PHYSICAL_PAGE_PX)
            * 4;
        let vsm_mask_bytes = (u64::from(width) * u64::from(height) * 4).max(64);
        let vsm_page_table_buf = hw.create_device_local_buffer(
            vsm_pt_bytes,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            None,
            true,
        )?;
        let vsm_phys_pool_buf = hw.create_device_local_buffer(
            vsm_pool_bytes,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            None,
            true,
        )?;
        let vsm_mask_buf = hw.create_device_local_buffer(
            vsm_mask_bytes,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            None,
            true,
        )?;
        let vsm_dummy_tris_buf =
            hw.create_device_local_buffer(48, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, None, true)?;

        let decal_uni_up = [
            MappedRingUpload::new(hw, size_of::<GpuDecalPassUniforms>())?,
            MappedRingUpload::new(hw, size_of::<GpuDecalPassUniforms>())?,
        ];
        let decal_cmd_up = [
            MappedRingUpload::new(hw, MAX_GPU_DECALS * size_of::<GpuDecalCmd>())?,
            MappedRingUpload::new(hw, MAX_GPU_DECALS * size_of::<GpuDecalCmd>())?,
        ];
        let froxel_uni_up = [
            MappedRingUpload::new(hw, size_of::<GpuFroxelUniforms>())?,
            MappedRingUpload::new(hw, size_of::<GpuFroxelUniforms>())?,
        ];
        let fog_vol_up = [
            MappedRingUpload::new(hw, MAX_GPU_FOG_VOLUMES * size_of::<GpuFogVolume>())?,
            MappedRingUpload::new(hw, MAX_GPU_FOG_VOLUMES * size_of::<GpuFogVolume>())?,
        ];
        let vsm_uni_up = [
            MappedRingUpload::new(hw, size_of::<GpuVsmUniforms>())?,
            MappedRingUpload::new(hw, size_of::<GpuVsmUniforms>())?,
        ];

        let mut desc_pool: VkDescriptorPool = 0;
        let mut decal_sets = [0u64; 2];
        let mut froxel_sets = [[0u64; 2]; 2];
        let mut vsm_sets = [0u64; 2];

        // SAFETY: Allocates persistent ring descriptor sets for decals, froxel fog (`[slot][parity]`), and VSM.
        unsafe {
            let pool_sizes = [
                VkDescriptorPoolSize {
                    ty: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                    descriptor_count: 64,
                },
                VkDescriptorPoolSize {
                    ty: VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                    descriptor_count: 4,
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
                max_sets: 8,
                pool_size_count: pool_sizes.len() as u32,
                p_pool_sizes: pool_sizes.as_ptr(),
            };
            let _ = (hw.dev_fns.create_descriptor_pool)(
                hw.device,
                addr_of!(dp_ci),
                null(),
                addr_of_mut!(desc_pool),
            );
            if let Some(ref dpso) = decal_pso {
                let dsls = [dpso.dsl, dpso.dsl];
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
                    decal_sets.as_mut_ptr(),
                );
            }
            if let Some(ref fpso) = froxel_inject_pso {
                let dsls = [fpso.dsl; 4];
                let mut flat = [0u64; 4];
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
                    flat.as_mut_ptr(),
                );
                froxel_sets = [[flat[0], flat[1]], [flat[2], flat[3]]];
            }
            if let Some(ref vpsos) = vsm_psos {
                let dsls = [vpsos[0].dsl, vpsos[0].dsl];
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
                    vsm_sets.as_mut_ptr(),
                );
            }
        }

        let mut inst = Self {
            decal_pso,
            froxel_inject_pso,
            froxel_march_pso,
            froxel_comp_pso,
            vsm_psos,
            desc_pool,
            decal_sets,
            froxel_sets,
            vsm_sets,
            decal_uni_up,
            decal_cmd_up,
            froxel_uni_up,
            fog_vol_up,
            vsm_uni_up,
            froxel_hist_bufs: [froxel_a, froxel_b],
            froxel_integ_buf: froxel_integ,
            vsm_page_table_buf,
            vsm_phys_pool_buf,
            vsm_mask_buf,
            vsm_dummy_tris_buf,
            width,
            height,
            froxel_parity: 0,
            vsm_tri_count: 0,
            queued_decals: Vec::new(),
            queued_fog_volumes: Vec::new(),
            vsm_enabled: true,
        };
        inst.rebind_attachments(
            hw,
            width,
            height,
            depth_buf,
            depth_size,
            [lights_buf_0, lights_buf_1],
            lights_cap,
            pbr_atlas_view,
            pbr_sampler,
            final_rgba_buf,
            final_rgba_size,
        );
        Ok(inst)
    }

    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub(crate) fn rebind_attachments(
        &mut self,
        hw: &VulkanHardwareRuntime,
        width: u32,
        height: u32,
        depth_buf: VkBuffer,
        depth_size: u64,
        lights_bufs: [VkBuffer; 2],
        lights_cap: u64,
        pbr_atlas_view: VkImageView,
        pbr_sampler: VkSampler,
        final_rgba_buf: VkBuffer,
        final_rgba_size: u64,
    ) {
        if (width, height) != (self.width, self.height) {
            let mask_bytes = (u64::from(width) * u64::from(height) * 4).max(64);
            if let Ok(new_mask) = hw.create_device_local_buffer(
                mask_bytes,
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                None,
                true,
            ) {
                // SAFETY: Caller waits for GPU idle before resizing resolution-dependent buffers.
                unsafe {
                    if self.vsm_mask_buf.0 != 0 {
                        (hw.dev_fns.destroy_buffer)(hw.device, self.vsm_mask_buf.0, null());
                    }
                    if self.vsm_mask_buf.1 != 0 {
                        (hw.dev_fns.free_memory)(hw.device, self.vsm_mask_buf.1, null());
                    }
                }
                self.vsm_mask_buf = new_mask;
            }
            self.width = width;
            self.height = height;
        }

        let froxel_bytes = FROXEL_COUNT * 16;
        let vsm_pt_bytes = 4097 * 4;
        let vsm_pool_bytes = u64::from(VSM_MAX_PHYSICAL_PAGES)
            * u64::from(VSM_PHYSICAL_PAGE_PX)
            * u64::from(VSM_PHYSICAL_PAGE_PX)
            * 4;
        let vsm_mask_bytes = (u64::from(self.width) * u64::from(self.height) * 4).max(64);

        let sbo_w =
            |set: u64, binding: u32, bi: *const VkDescriptorBufferInfo| VkWriteDescriptorSet {
                s_type: STYPE_WRITE_DESCRIPTOR_SET,
                p_next: null(),
                dst_set: set,
                dst_binding: binding,
                dst_array_element: 0,
                descriptor_count: 1,
                descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                p_image_info: null(),
                p_buffer_info: bi,
                p_texel_buffer_view: null(),
            };

        for slot in 0..2 {
            // SAFETY: Updates persistent ring descriptor sets once on creation or attachment resize.
            unsafe {
                if self.decal_sets[slot] != 0 {
                    let b0 = VkDescriptorBufferInfo {
                        buffer: self.decal_uni_up[slot].buf,
                        offset: 0,
                        range: self.decal_uni_up[slot].cap as u64,
                    };
                    let b1 = VkDescriptorBufferInfo {
                        buffer: depth_buf,
                        offset: 0,
                        range: depth_size.max(4),
                    };
                    let b2 = VkDescriptorBufferInfo {
                        buffer: self.decal_cmd_up[slot].buf,
                        offset: 0,
                        range: self.decal_cmd_up[slot].cap as u64,
                    };
                    let i3 = VkDescriptorImageInfo {
                        sampler: 0,
                        image_view: pbr_atlas_view,
                        image_layout: VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                    };
                    let i4 = VkDescriptorImageInfo {
                        sampler: pbr_sampler,
                        image_view: 0,
                        image_layout: 0,
                    };
                    let b5 = VkDescriptorBufferInfo {
                        buffer: final_rgba_buf,
                        offset: 0,
                        range: final_rgba_size.max(4),
                    };
                    let writes = [
                        sbo_w(self.decal_sets[slot], 0, addr_of!(b0)),
                        sbo_w(self.decal_sets[slot], 1, addr_of!(b1)),
                        sbo_w(self.decal_sets[slot], 2, addr_of!(b2)),
                        VkWriteDescriptorSet {
                            s_type: STYPE_WRITE_DESCRIPTOR_SET,
                            p_next: null(),
                            dst_set: self.decal_sets[slot],
                            dst_binding: 3,
                            dst_array_element: 0,
                            descriptor_count: 1,
                            descriptor_type: VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                            p_image_info: addr_of!(i3).cast::<c_void>(),
                            p_buffer_info: null(),
                            p_texel_buffer_view: null(),
                        },
                        VkWriteDescriptorSet {
                            s_type: STYPE_WRITE_DESCRIPTOR_SET,
                            p_next: null(),
                            dst_set: self.decal_sets[slot],
                            dst_binding: 4,
                            dst_array_element: 0,
                            descriptor_count: 1,
                            descriptor_type: VK_DESCRIPTOR_TYPE_SAMPLER,
                            p_image_info: addr_of!(i4).cast::<c_void>(),
                            p_buffer_info: null(),
                            p_texel_buffer_view: null(),
                        },
                        sbo_w(self.decal_sets[slot], 5, addr_of!(b5)),
                    ];
                    (hw.dev_fns.update_descriptor_sets)(
                        hw.device,
                        writes.len() as u32,
                        writes.as_ptr(),
                        0,
                        null(),
                    );
                }

                for parity in 0..2 {
                    let fset = self.froxel_sets[slot][parity];
                    if fset == 0 {
                        continue;
                    }
                    let fb0 = VkDescriptorBufferInfo {
                        buffer: self.froxel_uni_up[slot].buf,
                        offset: 0,
                        range: self.froxel_uni_up[slot].cap as u64,
                    };
                    let fb1 = VkDescriptorBufferInfo {
                        buffer: self.fog_vol_up[slot].buf,
                        offset: 0,
                        range: self.fog_vol_up[slot].cap as u64,
                    };
                    let fb2 = VkDescriptorBufferInfo {
                        buffer: lights_bufs[slot],
                        offset: 0,
                        range: lights_cap.max(64),
                    };
                    let fb3 = VkDescriptorBufferInfo {
                        buffer: self.froxel_hist_bufs[parity].0,
                        offset: 0,
                        range: froxel_bytes,
                    };
                    let fb4 = VkDescriptorBufferInfo {
                        buffer: self.froxel_hist_bufs[1 - parity].0,
                        offset: 0,
                        range: froxel_bytes,
                    };
                    let fb5 = VkDescriptorBufferInfo {
                        buffer: self.froxel_integ_buf.0,
                        offset: 0,
                        range: froxel_bytes,
                    };
                    let fb6 = VkDescriptorBufferInfo {
                        buffer: depth_buf,
                        offset: 0,
                        range: depth_size.max(4),
                    };
                    let fb7 = VkDescriptorBufferInfo {
                        buffer: final_rgba_buf,
                        offset: 0,
                        range: final_rgba_size.max(4),
                    };
                    let fwrites = [
                        sbo_w(fset, 0, addr_of!(fb0)),
                        sbo_w(fset, 1, addr_of!(fb1)),
                        sbo_w(fset, 2, addr_of!(fb2)),
                        sbo_w(fset, 3, addr_of!(fb3)),
                        sbo_w(fset, 4, addr_of!(fb4)),
                        sbo_w(fset, 5, addr_of!(fb5)),
                        sbo_w(fset, 6, addr_of!(fb6)),
                        sbo_w(fset, 7, addr_of!(fb7)),
                    ];
                    (hw.dev_fns.update_descriptor_sets)(
                        hw.device,
                        fwrites.len() as u32,
                        fwrites.as_ptr(),
                        0,
                        null(),
                    );
                }

                if self.vsm_sets[slot] != 0 {
                    let vb0 = VkDescriptorBufferInfo {
                        buffer: self.vsm_uni_up[slot].buf,
                        offset: 0,
                        range: self.vsm_uni_up[slot].cap as u64,
                    };
                    let vb1 = VkDescriptorBufferInfo {
                        buffer: depth_buf,
                        offset: 0,
                        range: depth_size.max(4),
                    };
                    let vb2 = VkDescriptorBufferInfo {
                        buffer: self.vsm_dummy_tris_buf.0,
                        offset: 0,
                        range: 48,
                    };
                    let vb3 = VkDescriptorBufferInfo {
                        buffer: self.vsm_page_table_buf.0,
                        offset: 0,
                        range: vsm_pt_bytes,
                    };
                    let vb4 = VkDescriptorBufferInfo {
                        buffer: self.vsm_phys_pool_buf.0,
                        offset: 0,
                        range: vsm_pool_bytes,
                    };
                    let vb5 = VkDescriptorBufferInfo {
                        buffer: self.vsm_mask_buf.0,
                        offset: 0,
                        range: vsm_mask_bytes,
                    };
                    let vwrites = [
                        sbo_w(self.vsm_sets[slot], 0, addr_of!(vb0)),
                        sbo_w(self.vsm_sets[slot], 1, addr_of!(vb1)),
                        sbo_w(self.vsm_sets[slot], 2, addr_of!(vb2)),
                        sbo_w(self.vsm_sets[slot], 3, addr_of!(vb3)),
                        sbo_w(self.vsm_sets[slot], 4, addr_of!(vb4)),
                        sbo_w(self.vsm_sets[slot], 5, addr_of!(vb5)),
                    ];
                    (hw.dev_fns.update_descriptor_sets)(
                        hw.device,
                        vwrites.len() as u32,
                        vwrites.as_ptr(),
                        0,
                        null(),
                    );
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub(crate) unsafe fn record_post_shade_passes(
        &mut self,
        hw: &VulkanHardwareRuntime,
        cmd_buf: VkCommandBuffer,
        slot_idx: usize,
        frame_uni: &GpuFrameUniforms,
        light_count: u32,
        atlas_tile_px: u32,
        swap_bgra: bool,
        frame_idx: u32,
    ) {
        let rw_bar = VkMemoryBarrier {
            s_type: STYPE_MEMORY_BARRIER,
            p_next: null(),
            src_access_mask: VK_ACCESS_SHADER_WRITE_BIT,
            dst_access_mask: VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
        };

        // 1. Virtual Shadow Map (`VSM`) page demand marking + page clear + PCF mask evaluation.
        // Skip dead VSM dispatches when no shadow-caster triangles are wired (`vsm_tri_count == 0`).
        if self.vsm_enabled && self.vsm_tri_count > 0 {
            if let Some(ref vpsos) = self.vsm_psos {
                let mut cascades = [GpuVsmCascadeDesc::default(); VSM_CLIPMAP_CASCADES];
                let radii = [8.0_f32, 24.0, 72.0, 220.0];
                for (ci, &rad) in radii.iter().enumerate() {
                    let snap = (rad * 2.0) / 32.0;
                    let cx = (frame_uni.camera_eye_fov[0] / snap).round() * snap;
                    let cz = (frame_uni.camera_eye_fov[2] / snap).round() * snap;
                    let inv_r = 1.0 / rad;
                    cascades[ci] = GpuVsmCascadeDesc {
                        light_view_proj: [
                            [inv_r, 0.0, 0.0, 0.0],
                            [0.0, 0.0, -inv_r, 0.0],
                            [0.0, -0.005, 0.0, 0.0],
                            [-cx * inv_r, cz * inv_r, 0.5, 1.0],
                        ],
                        cascade_origin_scale: [cx, 0.0, cz, rad],
                        page_offset_bias: [(ci as u32) * 1024, ci as u32, (0.003_f32).to_bits(), 1],
                    };
                }
                let vuni = GpuVsmUniforms {
                    cam_eye_fov: frame_uni.camera_eye_fov,
                    cam_forward_aspect: frame_uni.camera_forward_aspect,
                    cam_right_pad: [
                        frame_uni.camera_right_exposure[0],
                        frame_uni.camera_right_exposure[1],
                        frame_uni.camera_right_exposure[2],
                        0.0,
                    ],
                    cam_up_pad: [
                        frame_uni.camera_up_time[0],
                        frame_uni.camera_up_time[1],
                        frame_uni.camera_up_time[2],
                        0.0,
                    ],
                    sun_dir_softness: [
                        frame_uni.sun_dir_lux[0],
                        frame_uni.sun_dir_lux[1],
                        frame_uni.sun_dir_lux[2],
                        1.25,
                    ],
                    counts: [self.width, self.height, 0, VSM_MAX_PHYSICAL_PAGES],
                    cascades,
                };
                // SAFETY: `GpuVsmUniforms` is `#[repr(C, align(16))]` POD.
                unsafe {
                    self.vsm_uni_up[slot_idx].write_bytes(std::slice::from_raw_parts(
                        addr_of!(vuni).cast::<u8>(),
                        size_of::<GpuVsmUniforms>(),
                    ));
                    let vset = self.vsm_sets[slot_idx];
                    (hw.dev_fns.cmd_bind_pipeline)(
                        cmd_buf,
                        VK_PIPELINE_BIND_POINT_COMPUTE,
                        vpsos[0].pipeline,
                    );
                    (hw.dev_fns.cmd_bind_descriptor_sets)(
                        cmd_buf,
                        VK_PIPELINE_BIND_POINT_COMPUTE,
                        vpsos[0].pipe_layout,
                        0,
                        1,
                        addr_of!(vset),
                        0,
                        null(),
                    );
                    (hw.dev_fns.cmd_dispatch)(cmd_buf, 17, 1, 1);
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
                        vpsos[1].pipeline,
                    );
                    (hw.dev_fns.cmd_dispatch)(
                        cmd_buf,
                        self.width.div_ceil(16),
                        self.height.div_ceil(16),
                        1,
                    );
                }
            }
        }

        // 2. GPU Projected `DBuffer` Decals (`<= 512` OBB decals)
        if !self.queued_decals.is_empty() {
            if let Some(ref dpso) = self.decal_pso {
                let d_cnt = self.queued_decals.len().min(MAX_GPU_DECALS);
                let duni = GpuDecalPassUniforms {
                    cam_eye_fov: frame_uni.camera_eye_fov,
                    cam_forward_aspect: frame_uni.camera_forward_aspect,
                    cam_right_sun_int: [
                        frame_uni.camera_right_exposure[0],
                        frame_uni.camera_right_exposure[1],
                        frame_uni.camera_right_exposure[2],
                        frame_uni.sun_dir_lux[3],
                    ],
                    cam_up_sky_int: [
                        frame_uni.camera_up_time[0],
                        frame_uni.camera_up_time[1],
                        frame_uni.camera_up_time[2],
                        frame_uni.fog_params[3],
                    ],
                    sun_dir_pad: frame_uni.sun_dir_lux,
                    counts: [
                        self.width,
                        self.height,
                        d_cnt as u32,
                        u32::from(swap_bgra) | (atlas_tile_px << 8),
                    ],
                };
                // SAFETY: `GpuDecalPassUniforms` and `GpuDecalCmd` are `#[repr(C, align(16))]` PODs.
                unsafe {
                    self.decal_uni_up[slot_idx].write_bytes(std::slice::from_raw_parts(
                        addr_of!(duni).cast::<u8>(),
                        size_of::<GpuDecalPassUniforms>(),
                    ));
                    self.decal_cmd_up[slot_idx].write_bytes(std::slice::from_raw_parts(
                        self.queued_decals.as_ptr().cast::<u8>(),
                        d_cnt * size_of::<GpuDecalCmd>(),
                    ));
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
                    let dset = self.decal_sets[slot_idx];
                    (hw.dev_fns.cmd_bind_pipeline)(
                        cmd_buf,
                        VK_PIPELINE_BIND_POINT_COMPUTE,
                        dpso.pipeline,
                    );
                    (hw.dev_fns.cmd_bind_descriptor_sets)(
                        cmd_buf,
                        VK_PIPELINE_BIND_POINT_COMPUTE,
                        dpso.pipe_layout,
                        0,
                        1,
                        addr_of!(dset),
                        0,
                        null(),
                    );
                    (hw.dev_fns.cmd_dispatch)(
                        cmd_buf,
                        self.width.div_ceil(8),
                        self.height.div_ceil(8),
                        1,
                    );
                }
            }
        }

        // 3. Temporal `80×45×48` 3D Froxel Volumetric Fog + Local Anomaly Volumes
        let base_sigma = frame_uni.sun_color_fog_density[3];
        if !self.queued_fog_volumes.is_empty() || base_sigma > 0.008 {
            if let (Some(ref p_inj), Some(ref p_mar), Some(ref p_cmp)) = (
                &self.froxel_inject_pso,
                &self.froxel_march_pso,
                &self.froxel_comp_pso,
            ) {
                let v_cnt = self.queued_fog_volumes.len().min(MAX_GPU_FOG_VOLUMES);
                let parity = self.froxel_parity & 1;
                let funi = GpuFroxelUniforms {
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
                        if frame_idx == 0
                            || (frame_uni.counts_and_flags[3]
                                & GpuFrameUniforms::FLAG_CAMERA_CUT_RESET)
                                != 0
                        {
                            0.0
                        } else {
                            0.85
                        },
                    ],
                    counts: [
                        self.width,
                        self.height,
                        (v_cnt as u32) | (light_count.min(64) << 8),
                        (frame_idx & 0xFFFF) | (u32::from(swap_bgra) << 16),
                    ],
                };
                // SAFETY: `GpuFroxelUniforms` and `GpuFogVolume` are `#[repr(C, align(16))]` PODs;
                // upload buffers are keyed by idle `slot_idx`, decoupled from `parity` ping-pong.
                unsafe {
                    self.froxel_uni_up[slot_idx].write_bytes(std::slice::from_raw_parts(
                        addr_of!(funi).cast::<u8>(),
                        size_of::<GpuFroxelUniforms>(),
                    ));
                    if v_cnt > 0 {
                        self.fog_vol_up[slot_idx].write_bytes(std::slice::from_raw_parts(
                            self.queued_fog_volumes.as_ptr().cast::<u8>(),
                            v_cnt * size_of::<GpuFogVolume>(),
                        ));
                    }
                    let fset = self.froxel_sets[slot_idx][parity];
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
                        p_inj.pipeline,
                    );
                    (hw.dev_fns.cmd_bind_descriptor_sets)(
                        cmd_buf,
                        VK_PIPELINE_BIND_POINT_COMPUTE,
                        p_inj.pipe_layout,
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
                        p_mar.pipeline,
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
                    (hw.dev_fns.cmd_bind_pipeline)(
                        cmd_buf,
                        VK_PIPELINE_BIND_POINT_COMPUTE,
                        p_cmp.pipeline,
                    );
                    (hw.dev_fns.cmd_dispatch)(
                        cmd_buf,
                        self.width.div_ceil(8),
                        self.height.div_ceil(8),
                        1,
                    );
                }
                self.froxel_parity ^= 1;
            }
        }
        let _ = (VK_ACCESS_TRANSFER_WRITE_BIT, size_of::<GpuPunctualLight>());
    }

    pub(crate) unsafe fn destroy(&mut self, hw: &VulkanHardwareRuntime) {
        // SAFETY: Caller has waited for GPU idle; destroys owned PSOs, pool, and VRAM/host buffers once.
        unsafe {
            if self.desc_pool != 0 {
                (hw.dev_fns.destroy_descriptor_pool)(hw.device, self.desc_pool, null());
                self.desc_pool = 0;
            }
            for pso in [
                self.decal_pso.take(),
                self.froxel_inject_pso.take(),
                self.froxel_march_pso.take(),
                self.froxel_comp_pso.take(),
            ]
            .into_iter()
            .flatten()
            {
                (hw.dev_fns.destroy_pipeline)(hw.device, pso.pipeline, null());
                (hw.dev_fns.destroy_pipeline_layout)(hw.device, pso.pipe_layout, null());
                (hw.dev_fns.destroy_descriptor_set_layout)(hw.device, pso.dsl, null());
                (hw.dev_fns.destroy_shader_module)(hw.device, pso.shader_mod, null());
            }
            if let Some(vpsos) = self.vsm_psos.take() {
                for pso in vpsos {
                    (hw.dev_fns.destroy_pipeline)(hw.device, pso.pipeline, null());
                    (hw.dev_fns.destroy_pipeline_layout)(hw.device, pso.pipe_layout, null());
                    (hw.dev_fns.destroy_descriptor_set_layout)(hw.device, pso.dsl, null());
                    (hw.dev_fns.destroy_shader_module)(hw.device, pso.shader_mod, null());
                }
            }
            for up in self
                .decal_uni_up
                .iter()
                .chain(self.decal_cmd_up.iter())
                .chain(self.froxel_uni_up.iter())
                .chain(self.fog_vol_up.iter())
                .chain(self.vsm_uni_up.iter())
            {
                if up.mapped != 0 {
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
                self.froxel_hist_bufs[0],
                self.froxel_hist_bufs[1],
                self.froxel_integ_buf,
                self.vsm_page_table_buf,
                self.vsm_phys_pool_buf,
                self.vsm_mask_buf,
                self.vsm_dummy_tris_buf,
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
