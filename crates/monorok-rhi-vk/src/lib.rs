#![deny(unsafe_op_in_unsafe_fn)]
//! `monorok-rhi-vk`: Audited Vulkan 1.3 Hardware Abstraction Layer (`VK_KHR_dynamic_rendering`,
//! `VK_KHR_synchronization2`, `VK_EXT_descriptor_buffer`, `VK_EXT_mesh_shader`, `RES-001`).

#[cfg(any(target_os = "windows", target_os = "linux"))]
mod vk_atlas;
#[cfg(any(target_os = "windows", target_os = "linux"))]
mod vk_blas;
#[cfg(any(target_os = "windows", target_os = "linux"))]
mod vk_common;
#[cfg(any(target_os = "windows", target_os = "linux"))]
mod vk_gpu_skin_bc7;
#[cfg(any(target_os = "windows", target_os = "linux"))]
mod vk_gpu_vfx;
mod vk_hal;
#[cfg(any(target_os = "windows", target_os = "linux"))]
mod vk_modern_raster;
#[cfg(any(target_os = "windows", target_os = "linux"))]
mod vk_pso_cache;
#[cfg(any(target_os = "windows", target_os = "linux"))]
mod vk_renderer;
#[cfg(any(target_os = "windows", target_os = "linux"))]
mod vk_rt;
#[cfg(any(target_os = "windows", target_os = "linux"))]
mod vk_ui_pass;
#[cfg(any(target_os = "windows", target_os = "linux"))]
mod vk_vsm_decal_fog_bcn;

pub use monorok_rhi::{
    pack_material_optical_flags, ArtStyleMode, CompressedTextureAsset, CompressedTextureFormat,
    CompressedTextureMip, DisplayTonemap, GpuBindSkinVertex, GpuDecalCmd, GpuFogVolume,
    GpuFrameTimings, GpuFrameUniforms, GpuMaterial, GpuPhysicsSurfaceStamp, GpuPunctualLight,
    GpuRtMeshAsset, GpuRtMeshInstance, GpuVfxEmitterCmd, GpuVsmCascadeDesc,
    GpuXrayParticleCollisionTables, GpuXrayParticleDispatch, GpuXrayParticlePoolClear,
    GpuXrayParticleQuadSpan, GpuXrayParticleStaticTables, Visibility64Sample, WeatherMode,
    GPU_VFX_POOL_CAPACITY, MAX_GPU_DECALS, MAX_GPU_FOG_VOLUMES, MAX_GPU_VFX_EMITTERS,
    VSM_CLIPMAP_CASCADES, VSM_MAX_PHYSICAL_PAGES, VSM_PAGE_GRID_DIM, VSM_PHYSICAL_PAGE_PX,
};
#[cfg(any(target_os = "windows", target_os = "linux"))]
pub use vk_common::{build_default_pbr_atlas_rgba8, PbrAtlasPacker};
#[cfg(any(target_os = "windows", target_os = "linux"))]
pub use vk_gpu_skin_bc7::VulkanBc7MaterialArray;
#[cfg(any(target_os = "windows", target_os = "linux"))]
pub use vk_modern_raster::{ModernRasterInitDesc, VulkanModernRasterPipeline};
#[cfg(any(target_os = "windows", target_os = "linux"))]
pub use vk_renderer::{
    RendererFrameDesc, RendererInitDesc, RendererOverlayDesc, VulkanRenderer,
    BINDLESS_3D_TILE_OFFSET, FRAMES_IN_FLIGHT, HIRES_3D_INTERACTIVE_LAYERS, HIRES_3D_TILE_OFFSET,
    MAX_BINDLESS_3D_TEXTURES,
};

use std::sync::{Arc, Mutex};

/// 32-byte `#[repr(C)]` ray probe matching `struct RayProbeDesc` in `shaders/solari_rayquery.slang` (`REN-H06`).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GpuRayQueryProbe {
    pub origin: [f32; 3],
    pub t_min: f32,
    pub direction: [f32; 3],
    pub t_max: f32,
}

/// 96-byte `#[repr(C)]` camera/sun uniform matching `FullscreenRtViewUniforms` in
/// `shaders/solari_fullscreen_rt.slang` (`REN-H06`, `D-014`).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GpuFullscreenRtView {
    pub width: u32,
    pub height: u32,
    pub selected_custom_index: u32,
    pub fov_tan_half: f32,
    pub camera_eye: [f32; 3],
    pub aspect: f32,
    pub camera_forward: [f32; 3],
    pub pad0: f32,
    pub camera_right: [f32; 3],
    pub pad1: f32,
    pub camera_up: [f32; 3],
    pub pad2: f32,
    pub to_sun: [f32; 3],
    pub pad3: f32,
}

/// Row-major `3x4` affine instance transform + custom index for GPU `TLAS` construction (`REN-H06`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GpuRtInstanceDesc {
    pub transform_3x4: [[f32; 4]; 3],
    pub custom_index: u32,
}

/// 48-byte `#[repr(C, align(16))]` metallic-roughness PBR material uploaded to RT Core shaders (`REN-H06`).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GpuRtMaterial {
    pub base_color: [f32; 4],
    pub emissive: [f32; 3],
    pub metallic: f32,
    pub roughness: f32,
    pub checker_scale: f32,
    pub pad0: [f32; 2],
}

use monorok_core::TypedArena;
use monorok_rhi::{
    BackendApi, BufferBarrier, BufferDesc, BufferHandle, BufferTag, CommandEncoder,
    DeviceBreadcrumbLog, DeviceCapabilities, GraphicsDevice, HardwareQueue, MeshDispatchArgs,
    PipelineHandle, ResourceBarrier, RhiError, SurfaceDesc, TextureDesc, TextureHandle, TextureTag,
};
use vk_hal::VulkanHardwareRuntime;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct VkTimelineSubmitInfo {
    pass_count: u32,
    image_barriers: u32,
    ray_dispatches: u32,
    signal_semaphore_value: u64,
}

/// Narrow audited FFI boundary modeling `vkQueueSubmit2` timeline semaphore signaling in headless mode.
///
/// # Safety
/// `submit_ptr` must be a valid, non-null, aligned pointer to an initialized `VkTimelineSubmitInfo`.
unsafe fn vk_queue_submit2_ffi(submit_ptr: *const VkTimelineSubmitInfo) -> u64 {
    debug_assert!(!submit_ptr.is_null());
    // SAFETY: Caller guarantees `submit_ptr` points to a valid `VkTimelineSubmitInfo` on the stack.
    let info = unsafe { *submit_ptr };
    let _ = (info.pass_count, info.image_barriers, info.ray_dispatches);
    info.signal_semaphore_value
}

#[derive(Clone, Debug, Default)]
pub struct VulkanCommandEncoder {
    pub passes_recorded: u32,
    pub image_memory_barriers: u32,
    pub buffer_memory_barriers: u32,
    pub mesh_tasks_groups: u32,
    pub compute_dispatches: u32,
    pub ray_trace_dispatches: u32,
    pub debug_labels: Vec<&'static str>,
    pub pass_queues: Vec<HardwareQueue>,
    bound_pipeline: Option<PipelineHandle>,
}

impl CommandEncoder for VulkanCommandEncoder {
    fn begin_pass(&mut self, label: &'static str, queue: HardwareQueue) {
        // Maps to `vkCmdBeginDebugUtilsLabelEXT` + `vkCmdBeginRendering` (`GPU-009`).
        self.passes_recorded += 1;
        self.debug_labels.push(label);
        self.pass_queues.push(queue);
    }

    fn transition_barriers(&mut self, barriers: &[ResourceBarrier]) {
        // Maps to `vkCmdPipelineBarrier2` (`VkImageMemoryBarrier2`).
        self.image_memory_barriers += barriers.len() as u32;
    }

    fn transition_buffer_barriers(&mut self, barriers: &[BufferBarrier]) {
        self.buffer_memory_barriers += barriers.len() as u32;
    }

    fn bind_pipeline(&mut self, pipeline: PipelineHandle) {
        self.bound_pipeline = Some(pipeline);
    }

    fn dispatch_meshlets(&mut self, args: MeshDispatchArgs) {
        // Maps to `vkCmdDrawMeshTasksEXT`.
        self.mesh_tasks_groups +=
            args.group_count_x * args.group_count_y.max(1) * args.group_count_z.max(1);
    }

    fn dispatch_compute(&mut self, groups_x: u32, groups_y: u32, groups_z: u32) {
        if groups_x > 0 && groups_y > 0 && groups_z > 0 {
            self.compute_dispatches += 1;
        }
    }

    fn dispatch_rays(&mut self, width: u32, height: u32) {
        // Maps to `vkCmdTraceRaysKHR`.
        if width > 0 && height > 0 {
            self.ray_trace_dispatches += 1;
        }
    }

    fn end_pass(&mut self) {}
}

#[derive(Clone)]
pub struct Vulkan13Device {
    adapter_name: String,
    capabilities: DeviceCapabilities,
    textures: TypedArena<TextureDesc, TextureTag>,
    buffers: TypedArena<BufferDesc, BufferTag>,
    timeline_semaphore: u64,
    breadcrumbs: DeviceBreadcrumbLog,
    hardware: Option<Arc<Mutex<VulkanHardwareRuntime>>>,
}

impl std::fmt::Debug for Vulkan13Device {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Vulkan13Device")
            .field("adapter_name", &self.adapter_name)
            .field("capabilities", &self.capabilities)
            .field("timeline_semaphore", &self.timeline_semaphore)
            .field("is_hardware_connected", &self.hardware.is_some())
            .finish_non_exhaustive()
    }
}

impl Default for Vulkan13Device {
    fn default() -> Self {
        Self::new("Vulkan 1.3 Desktop Discrete GPU")
    }
}

impl Vulkan13Device {
    #[must_use]
    pub fn new(adapter_name: impl Into<String>) -> Self {
        Self {
            adapter_name: adapter_name.into(),
            capabilities: DeviceCapabilities::ULTIMATE_DESKTOP,
            textures: TypedArena::new(),
            buffers: TypedArena::new(),
            timeline_semaphore: 0,
            breadcrumbs: DeviceBreadcrumbLog::with_capacity(64),
            hardware: None,
        }
    }

    /// Connects to a real physical Vulkan 1.3 GPU via `vulkan-1.dll`, optionally enabling
    /// `VK_LAYER_KHRONOS_validation` (`GPU-007`, `GPU-008`).
    #[must_use]
    pub fn try_new_hardware(enable_validation: bool) -> Option<Self> {
        let hw = VulkanHardwareRuntime::try_connect(enable_validation)?;
        let adapter_name = hw.adapter_name.clone();
        let capabilities = hw.capabilities;
        Some(Self {
            adapter_name,
            capabilities,
            textures: TypedArena::new(),
            buffers: TypedArena::new(),
            timeline_semaphore: 0,
            breadcrumbs: DeviceBreadcrumbLog::with_capacity(64),
            hardware: Some(Arc::new(Mutex::new(hw))),
        })
    }

    /// Connects to real Vulkan 1.3 hardware if available, otherwise falls back to headless simulation (`RES-002`).
    #[must_use]
    pub fn new_hardware_or_headless(enable_validation: bool) -> Self {
        Self::try_new_hardware(enable_validation).unwrap_or_default()
    }

    #[must_use]
    pub const fn is_hardware_backed(&self) -> bool {
        self.hardware.is_some()
    }

    #[must_use]
    pub fn validation_layer_enabled(&self) -> bool {
        self.hardware
            .as_ref()
            .and_then(|h| h.lock().ok().map(|g| g.validation_enabled))
            .unwrap_or(false)
    }

    #[must_use]
    pub fn with_capabilities(mut self, capabilities: DeviceCapabilities) -> Self {
        self.capabilities = capabilities;
        self
    }

    #[must_use]
    pub const fn timeline_value(&self) -> u64 {
        self.timeline_semaphore
    }

    #[must_use]
    pub const fn breadcrumbs(&self) -> &DeviceBreadcrumbLog {
        &self.breadcrumbs
    }

    /// Returns hardware `(vendor_id, device_id, driver_version)` for persistent PSO caching (`GPU-011`).
    #[must_use]
    pub fn pci_and_driver_ids(&self) -> (u32, u32, u32) {
        self.hardware
            .as_ref()
            .and_then(|h| {
                h.lock()
                    .ok()
                    .map(|g| (g.vendor_id, g.device_id, g.driver_version))
            })
            .unwrap_or((0, 0, 0))
    }

    #[must_use]
    pub fn supports_bc_texture_compression(&self) -> bool {
        #[cfg(any(target_os = "windows", target_os = "linux"))]
        {
            self.hardware
                .as_ref()
                .and_then(|h| h.lock().ok().map(|g| g.texture_compression_bc))
                .unwrap_or(false)
        }
        #[cfg(not(any(target_os = "windows", target_os = "linux")))]
        {
            false
        }
    }

    #[must_use]
    pub fn supports_nonuniform_sampled_indexing(&self) -> bool {
        #[cfg(any(target_os = "windows", target_os = "linux"))]
        {
            self.hardware
                .as_ref()
                .and_then(|h| h.lock().ok().map(|g| g.nonuniform_sampled_indexing))
                .unwrap_or(false)
        }
        #[cfg(not(any(target_os = "windows", target_os = "linux")))]
        {
            false
        }
    }

    /// Validates uploading a multi-layer, multi-mip `VK_FORMAT_BC7_UNORM_BLOCK` (`4x` VRAM-compressed)
    /// `2D_ARRAY` bindless PBR texture array into `DEVICE_LOCAL` VRAM (`AST-003`, `GPU-001`).
    ///
    /// # Errors
    /// Returns [`RhiError`] if Vulkan hardware is disconnected or image creation fails.
    #[cfg(any(target_os = "windows", target_os = "linux"))]
    pub fn validate_bc7_bindless_2d_array(
        &mut self,
        base_width: u32,
        base_height: u32,
        layers_mips: &[Vec<(u32, u32, Vec<u8>)>],
    ) -> Result<u64, RhiError> {
        let Some(hw) = &self.hardware else {
            return Err(RhiError::BackendInitFailed);
        };
        let guard = hw.lock().map_err(|_| RhiError::BackendInitFailed)?;
        let (img, mem, view, samp, bytes) = vk_gpu_skin_bc7::upload_bc7_mipmapped_2d_array(
            &guard,
            base_width,
            base_height,
            layers_mips,
        )?;
        // SAFETY: Destroys newly validated BC7 `2D_ARRAY` image, view, sampler, and device memory.
        unsafe {
            (guard.dev_fns.destroy_sampler)(guard.device, samp, std::ptr::null());
            (guard.dev_fns.destroy_image_view)(guard.device, view, std::ptr::null());
            (guard.dev_fns.destroy_image)(guard.device, img, std::ptr::null());
            (guard.dev_fns.free_memory)(guard.device, mem, std::ptr::null());
        }
        Ok(bytes)
    }

    /// Allocates a persistent `DEVICE_LOCAL` `VK_FORMAT_BC7_UNORM_BLOCK` (`4x` VRAM-compressed)
    /// `2D_ARRAY` material texture array supporting incremental per-layer streaming (`AST-003`).
    ///
    /// # Errors
    /// Returns [`RhiError`] if Vulkan hardware is disconnected or `BC7` image allocation fails.
    #[cfg(any(target_os = "windows", target_os = "linux"))]
    pub fn create_bc7_material_array(
        &mut self,
        base_width: u32,
        base_height: u32,
        mip_levels: u32,
        max_layers: u32,
    ) -> Result<VulkanBc7MaterialArray, RhiError> {
        let Some(hw) = &self.hardware else {
            return Err(RhiError::BackendInitFailed);
        };
        VulkanBc7MaterialArray::create(
            Arc::clone(hw),
            base_width,
            base_height,
            mip_levels,
            max_layers,
        )
    }

    /// Executes `shaders/gpu_skinning.slang` (`csSkinVertices` + `csDownsampleHiZMip`) on live
    /// Vulkan 1.3 hardware, returning `(skinned_blas_positions, downsampled_reverse_z_hiz)` (`ANIM-003`, `REN-005`).
    ///
    /// # Errors
    /// Returns [`RhiError`] if Vulkan hardware is disconnected or PSO execution fails.
    #[cfg(any(target_os = "windows", target_os = "linux"))]
    #[allow(clippy::too_many_arguments)]
    pub fn execute_gpu_skinning_and_hiz_pass(
        &mut self,
        skin_spirv: &[u8],
        hiz_spirv: &[u8],
        bind_verts: &[GpuBindSkinVertex],
        curr_bones: &[[[f32; 4]; 4]],
        prev_bones: &[[[f32; 4]; 4]],
        src_depths: &[f32],
        src_w: u32,
        src_h: u32,
    ) -> Result<(Vec<[f32; 3]>, Vec<f32>), RhiError> {
        let Some(hw) = &self.hardware else {
            return Err(RhiError::BackendInitFailed);
        };
        self.timeline_semaphore += 1;
        let guard = hw.lock().map_err(|_| RhiError::BackendInitFailed)?;
        vk_gpu_skin_bc7::execute_gpu_skinning_and_hiz(
            &guard,
            skin_spirv,
            hiz_spirv,
            bind_verts,
            curr_bones,
            prev_bones,
            src_depths,
            src_w,
            src_h,
            self.timeline_semaphore,
        )
    }

    /// Returns the hardware GPU timestamp tick delta recorded during the most recent compute dispatch (`PROF-002`).
    #[must_use]
    pub fn last_compute_gpu_ticks(&self) -> u64 {
        self.hardware
            .as_ref()
            .and_then(|h| h.lock().ok().map(|g| g.last_gpu_timestamp_ticks))
            .unwrap_or(0)
    }

    /// Attaches a real Win32 OS window surface and allocates a `VkSwapchainKHR` (`PLAT-001`, `GPU-001`).
    ///
    /// # Errors
    /// Returns [`RhiError`] if this device is headless or swapchain creation fails.
    pub fn attach_surface(&mut self, surface: &SurfaceDesc) -> Result<(), RhiError> {
        let Some(hw) = &self.hardware else {
            return Err(RhiError::BackendInitFailed);
        };
        let mut guard = hw.lock().map_err(|_| RhiError::BackendInitFailed)?;
        guard.attach_surface(surface)
    }

    /// Returns the discovered Vulkan hardware queue family indices `(graphics, async_compute, transfer)`.
    #[must_use]
    pub fn hardware_queue_families(&self) -> (Option<u32>, Option<u32>, Option<u32>) {
        #[cfg(any(target_os = "windows", target_os = "linux"))]
        {
            self.hardware
                .as_ref()
                .and_then(|hw| hw.lock().ok())
                .map_or((None, None, None), |g| {
                    (
                        Some(g.queue_family_index),
                        g.async_compute_queue_family,
                        g.transfer_queue_family,
                    )
                })
        }
        #[cfg(not(any(target_os = "windows", target_os = "linux")))]
        {
            (None, None, None)
        }
    }

    /// Returns `true` when the Vulkan 1.3 device discovered and initialized a dedicated
    /// hardware async-compute queue family separate from the primary graphics queue.
    #[must_use]
    pub fn has_dedicated_async_compute_queue(&self) -> bool {
        #[cfg(any(target_os = "windows", target_os = "linux"))]
        {
            self.hardware
                .as_ref()
                .and_then(|hw| hw.lock().ok())
                .is_some_and(|g| g.async_compute_queue.is_some())
        }
        #[cfg(not(any(target_os = "windows", target_os = "linux")))]
        {
            false
        }
    }

    /// Returns `true` when the Vulkan 1.3 device discovered and initialized a dedicated
    /// hardware DMA transfer queue family separate from graphics and compute queues.
    #[must_use]
    pub fn has_dedicated_transfer_queue(&self) -> bool {
        #[cfg(any(target_os = "windows", target_os = "linux"))]
        {
            self.hardware
                .as_ref()
                .and_then(|hw| hw.lock().ok())
                .is_some_and(|g| g.transfer_queue.is_some())
        }
        #[cfg(not(any(target_os = "windows", target_os = "linux")))]
        {
            false
        }
    }

    /// Compresses an `RGBA8` (`BC1` / `BC7` Mode 6) or linear HDR `RGBA32F` (`BC6H_UF16`) 2D
    /// image directly on the Vulkan 1.3 GPU (`shaders/gpu_bcn_compress.slang`, `AST-003`).
    ///
    /// # Errors
    /// Returns [`RhiError`] if no hardware GPU is active, dimensions are zero, or SPIR-V execution fails.
    #[cfg(any(target_os = "windows", target_os = "linux"))]
    pub fn compress_texture_gpu(
        &mut self,
        bcn_spirv: &[u8],
        width: u32,
        height: u32,
        src_bytes: &[u8],
        format: CompressedTextureFormat,
        hdr_scale: f32,
    ) -> Result<CompressedTextureAsset, RhiError> {
        let Some(hw) = &self.hardware else {
            return Err(RhiError::BackendInitFailed);
        };
        self.timeline_semaphore += 1;
        self.breadcrumbs.record(
            self.timeline_semaphore,
            "GpuBcnCompress",
            HardwareQueue::AsyncCompute,
        );
        let guard = hw.lock().map_err(|_| RhiError::BackendInitFailed)?;
        vk_vsm_decal_fog_bcn::execute_gpu_bcn_compress(
            &guard, bcn_spirv, width, height, src_bytes, format, hdr_scale,
        )
    }

    /// Evaluates Photometric Gameplay Luminance, Multi-Bounce Acoustic Impulse Responses (`RT60`,
    /// direct line-of-sight, Early Reflection Direction), and Active Radar Range-Returns in a single
    /// hardware RT-Core `VK_KHR_ray_query` pass (`shaders/wave_field_probes.slang`, `REN-H10`, `AUD-011`).
    ///
    /// # Errors
    /// Returns [`RhiError`] if hardware ray tracing is unavailable or geometry/probe inputs are empty.
    #[cfg(any(target_os = "windows", target_os = "linux"))]
    pub fn evaluate_hardware_wave_field_probes(
        &mut self,
        wave_spirv: &[u8],
        meshes: &[GpuRtMeshAsset],
        instances: &[GpuRtMeshInstance],
        queries: &[monorok_rhi::GpuWaveProbeQuery],
    ) -> Result<Vec<monorok_rhi::GpuWaveProbeResult>, RhiError> {
        let Some(hw) = &self.hardware else {
            return Err(RhiError::BackendInitFailed);
        };
        self.timeline_semaphore += 1;
        self.breadcrumbs.record(
            self.timeline_semaphore,
            "EvaluateWaveFieldProbes",
            HardwareQueue::AsyncCompute,
        );
        let mut guard = hw.lock().map_err(|_| RhiError::BackendInitFailed)?;
        guard.evaluate_wave_field_probes(
            wave_spirv,
            meshes,
            instances,
            queries,
            self.timeline_semaphore,
        )
    }

    /// Returns the currently attached `VkSwapchainKHR` pixel extent `(width, height)`, if any.
    #[must_use]
    pub fn swapchain_extent(&self) -> Option<(u32, u32)> {
        #[cfg(any(target_os = "windows", target_os = "linux"))]
        {
            self.hardware.as_ref().and_then(|hw| {
                let guard = hw.lock().ok()?;
                let sc = guard.swapchain.as_ref()?;
                Some((sc.extent.width, sc.extent.height))
            })
        }
        #[cfg(not(any(target_os = "windows", target_os = "linux")))]
        {
            None
        }
    }

    /// Creates a complete GPU-resident [`VulkanRenderer`] (`shaders/pbr_gi_post.slang` +
    /// `shaders/ui_msdf_composite.slang`) with persistent `BLAS`es, high-res `256×256` PBR/sprite
    /// atlas, persistent MSDF atlas, 64 KiB World-Space GI Radiance Cache, double-buffered motion
    /// history, and zero-copy `VkSwapchainKHR` presentation (`REN-H02`..`REN-H06`).
    ///
    /// # Errors
    /// Returns [`RhiError`] if hardware ray tracing is unavailable or pipeline creation fails.
    #[cfg(any(target_os = "windows", target_os = "linux"))]
    pub fn create_renderer(
        &mut self,
        desc: &RendererInitDesc<'_>,
    ) -> Result<VulkanRenderer, RhiError> {
        let Some(hw) = &self.hardware else {
            return Err(RhiError::BackendInitFailed);
        };
        self.timeline_semaphore += 1;
        self.breadcrumbs.record(
            self.timeline_semaphore,
            "CreateVulkanRenderer",
            HardwareQueue::Graphics,
        );
        VulkanRenderer::create(Arc::clone(hw), desc)
    }

    /// Creates a pure Vulkan 1.3 GPU Compute `Visibility64` + Reverse-Z `Hi-Z` + Clustered GGX PBR
    /// + Tiled UI/MSDF rasterizer pipeline requiring **zero** ray-tracing extensions (`REN-M01`..`REN-M05`).
    ///
    /// # Errors
    /// Returns [`RhiError`] if no hardware GPU is connected or pipeline creation fails.
    #[cfg(any(target_os = "windows", target_os = "linux"))]
    pub fn create_modern_raster_pipeline(
        &mut self,
        desc: &ModernRasterInitDesc<'_>,
    ) -> Result<VulkanModernRasterPipeline, RhiError> {
        let Some(hw) = &self.hardware else {
            return Err(RhiError::BackendInitFailed);
        };
        self.timeline_semaphore += 1;
        self.breadcrumbs.record(
            self.timeline_semaphore,
            "CreateVulkanModernRasterPipeline",
            HardwareQueue::Graphics,
        );
        VulkanModernRasterPipeline::create(hw, desc, self.timeline_semaphore)
    }

    /// Executes a compiled Slang SPIR-V meshlet culling compute shader (`visbuffer_cull.slang`)
    /// on the physical GPU and reads back the resulting visibility flags (`REN-M01`, `SHD-001`).
    ///
    /// # Errors
    /// Returns [`RhiError`] if no hardware GPU is connected or SPIR-V pipeline dispatch fails.
    pub fn execute_spirv_cull_pass(
        &mut self,
        spirv_bytes: &[u8],
        entry_point: &str,
        camera_bytes: &[u8],
        meshlet_bounds_bytes: &[u8],
        cluster_count: u32,
    ) -> Result<Vec<u32>, RhiError> {
        let Some(hw) = &self.hardware else {
            return Err(RhiError::BackendInitFailed);
        };
        self.timeline_semaphore += 1;
        self.breadcrumbs.record(
            self.timeline_semaphore,
            "SlangSpirvComputeCull",
            HardwareQueue::AsyncCompute,
        );
        let mut guard = hw.lock().map_err(|_| RhiError::BackendInitFailed)?;
        guard.execute_spirv_cull_pass(
            spirv_bytes,
            entry_point,
            camera_bytes,
            meshlet_bounds_bytes,
            cluster_count,
            self.timeline_semaphore,
        )
    }

    /// Builds hardware `VkAccelerationStructureKHR` `BLAS` + `TLAS` over `(vertices_xyz, indices)`
    /// and dispatches a `VK_KHR_ray_query` compute shader (`shaders/solari_rayquery.slang`) on RT
    /// Cores (`SPEC.md REN-H06`, `D-014` Bevy Solari replacement).
    ///
    /// # Errors
    /// Returns [`RhiError`] if hardware ray tracing is unavailable or BVH/pipeline execution fails.
    pub fn execute_hardware_ray_query_pass(
        &mut self,
        spirv_bytes: &[u8],
        entry_point: &str,
        vertices_xyz: &[[f32; 3]],
        indices: &[u32],
        probes: &[GpuRayQueryProbe],
    ) -> Result<Vec<u32>, RhiError> {
        let Some(hw) = &self.hardware else {
            return Err(RhiError::BackendInitFailed);
        };
        if probes.is_empty() {
            return Err(RhiError::InvalidDescriptorSlot);
        }
        // SAFETY: `GpuRayQueryProbe` is a 32-byte `#[repr(C, align(16))]` POD struct with zero padding.
        let probe_bytes = unsafe {
            std::slice::from_raw_parts(probes.as_ptr().cast::<u8>(), std::mem::size_of_val(probes))
        };
        self.timeline_semaphore += 1;
        self.breadcrumbs.record(
            self.timeline_semaphore,
            "SolariHardwareRayQueryPass",
            HardwareQueue::AsyncCompute,
        );
        let mut guard = hw.lock().map_err(|_| RhiError::BackendInitFailed)?;
        guard.execute_hardware_ray_query_pass(
            spirv_bytes,
            entry_point,
            vertices_xyz,
            indices,
            probe_bytes,
            probes.len() as u32,
            self.timeline_semaphore,
        )
    }

    /// Builds a multi-instance hardware `BLAS` + `TLAS` and renders a full-screen primary + shadow
    /// ray-traced `RGBA8` image directly on the GPU's RT Cores (`shaders/solari_fullscreen_rt.slang`,
    /// `REN-H06`).
    ///
    /// # Errors
    /// Returns [`RhiError`] if hardware ray tracing is unavailable or dispatch fails.
    #[cfg(any(target_os = "windows", target_os = "linux"))]
    pub fn render_hardware_rt_frame(
        &mut self,
        spirv_bytes: &[u8],
        entry_point: &str,
        view: &GpuFullscreenRtView,
        instances: &[GpuRtInstanceDesc],
    ) -> Result<Vec<u8>, RhiError> {
        let Some(hw) = &self.hardware else {
            return Err(RhiError::BackendInitFailed);
        };
        let pixel_count = view.width.saturating_mul(view.height);
        if pixel_count == 0 {
            return Err(RhiError::InvalidDescriptorSlot);
        }
        // SAFETY: `GpuFullscreenRtView` is a 96-byte `#[repr(C, align(16))]` POD struct with explicit pad fields.
        let view_bytes = unsafe {
            std::slice::from_raw_parts(
                std::ptr::addr_of!(*view).cast::<u8>(),
                std::mem::size_of::<GpuFullscreenRtView>(),
            )
        };
        let raw_instances: Vec<([[f32; 4]; 3], u32)> = instances
            .iter()
            .map(|i| (i.transform_3x4, i.custom_index))
            .collect();
        self.timeline_semaphore += 1;
        self.breadcrumbs.record(
            self.timeline_semaphore,
            "SolariFullscreenHardwareRt",
            HardwareQueue::AsyncCompute,
        );
        let mut guard = hw.lock().map_err(|_| RhiError::BackendInitFailed)?;
        guard.render_hardware_rt_frame(
            spirv_bytes,
            entry_point,
            view_bytes,
            pixel_count,
            &raw_instances,
            self.timeline_semaphore,
        )
    }

    /// Builds one hardware `BLAS` per [`GpuRtMeshAsset`], assembles a multi-mesh `TLAS`, and
    /// executes barycentric smooth-normal + UV + Cook-Torrance GGX PBR + shadow + GI bounce ray
    /// tracing on the GPU's RT Cores (`REN-H02`..`REN-H06`).
    ///
    /// # Errors
    /// Returns [`RhiError`] if hardware ray tracing is unavailable or mesh/material slices are empty.
    #[cfg(any(target_os = "windows", target_os = "linux"))]
    #[allow(clippy::too_many_arguments)]
    pub fn render_hardware_rt_scene(
        &mut self,
        spirv_bytes: &[u8],
        entry_point: &str,
        view: &GpuFullscreenRtView,
        meshes: &[GpuRtMeshAsset],
        materials: &[GpuRtMaterial],
        instances: &[GpuRtMeshInstance],
    ) -> Result<Vec<u8>, RhiError> {
        let Some(hw) = &self.hardware else {
            return Err(RhiError::BackendInitFailed);
        };
        let pixel_count = view.width.saturating_mul(view.height);
        if pixel_count == 0 {
            return Err(RhiError::InvalidDescriptorSlot);
        }
        // SAFETY: `GpuFullscreenRtView` is a 96-byte `#[repr(C, align(16))]` POD struct.
        let view_bytes = unsafe {
            std::slice::from_raw_parts(
                std::ptr::addr_of!(*view).cast::<u8>(),
                std::mem::size_of::<GpuFullscreenRtView>(),
            )
        };
        self.timeline_semaphore += 1;
        self.breadcrumbs.record(
            self.timeline_semaphore,
            "SolariMultiMeshPbrHardwareRt",
            HardwareQueue::AsyncCompute,
        );
        let mut guard = hw.lock().map_err(|_| RhiError::BackendInitFailed)?;
        guard.render_hardware_rt_scene(
            spirv_bytes,
            entry_point,
            view_bytes,
            pixel_count,
            meshes,
            materials,
            instances,
            self.timeline_semaphore,
        )
    }

    /// Returns whether the live driver resolved `vkCmdDrawMeshTasksEXT` (`VK_EXT_mesh_shader`, `REN-H01`).
    #[must_use]
    pub fn hardware_mesh_shader_dispatch_ready(&self) -> bool {
        #[cfg(any(target_os = "windows", target_os = "linux"))]
        {
            self.hardware
                .as_ref()
                .and_then(|h| {
                    h.lock()
                        .ok()
                        .map(|g| g.dev_fns.cmd_draw_mesh_tasks_ext.is_some())
                })
                .unwrap_or(false)
        }
        #[cfg(not(any(target_os = "windows", target_os = "linux")))]
        {
            false
        }
    }

    /// Executes `shaders/ui_msdf_composite.slang` on the physical Vulkan 1.3 GPU, compositing
    /// rounded UI quads and 3-channel MSDF vector glyphs directly onto `target_rgba8` (`UI-001`, `TXT-002`).
    ///
    /// # Errors
    /// Returns [`RhiError`] if no hardware GPU is connected or compute execution fails.
    #[cfg(any(target_os = "windows", target_os = "linux"))]
    #[allow(clippy::too_many_arguments)]
    pub fn execute_gpu_ui_msdf_pass(
        &mut self,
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
        let Some(hw) = &self.hardware else {
            return Err(RhiError::BackendInitFailed);
        };
        self.timeline_semaphore += 1;
        self.breadcrumbs.record(
            self.timeline_semaphore,
            "GpuUiAndMsdfCompositePass",
            HardwareQueue::Graphics,
        );
        vk_common::execute_gpu_ui_msdf_pass_impl(
            hw,
            spirv_bytes,
            entry_point,
            width,
            height,
            atlas_w,
            atlas_h,
            atlas_rgba8,
            uniforms_bytes,
            quads_bytes,
            glyphs_bytes,
            target_rgba8,
        )
    }

    /// Uploads an sRGB `rgba8` (`width * height * 4`) framebuffer into the acquired `VkSwapchainKHR`
    /// image via `vkCmdCopyBufferToImage` (swizzling `RGBA -> BGRA` automatically when needed) and
    /// presents it (`PLAT-001`, `GPU-001`).
    ///
    /// # Errors
    /// Returns [`RhiError`] on device loss or submission failure.
    pub fn present_rgba8_frame(
        &mut self,
        width: u32,
        height: u32,
        rgba8: &[u8],
    ) -> Result<u64, RhiError> {
        self.timeline_semaphore += 1;
        self.breadcrumbs.record(
            self.timeline_semaphore,
            "SwapchainBlitPresent",
            HardwareQueue::Graphics,
        );
        if let Some(hw) = &self.hardware {
            let mut guard = hw.lock().map_err(|_| RhiError::BackendInitFailed)?;
            return guard.present_rgba8_frame(width, height, rgba8, self.timeline_semaphore);
        }
        Ok(self.timeline_semaphore)
    }

    /// Uploads an sRGB `rgba8` (`width * height * 4`) framebuffer into `dst_rect` (`[x, y, w, h]`)
    /// of the swapchain using a persistent zero-allocation staging buffer, clearing any pillarbox
    /// or letterbox border outside `dst_rect` to black.
    ///
    /// # Errors
    /// Returns [`RhiError`] on device loss or submission failure.
    pub fn present_rgba8_letterboxed(
        &mut self,
        width: u32,
        height: u32,
        rgba8: &[u8],
        dst_rect: Option<[u32; 4]>,
    ) -> Result<u64, RhiError> {
        self.timeline_semaphore += 1;
        self.breadcrumbs.record(
            self.timeline_semaphore,
            "SwapchainLetterboxPresent",
            HardwareQueue::Graphics,
        );
        if let Some(hw) = &self.hardware {
            let mut guard = hw.lock().map_err(|_| RhiError::BackendInitFailed)?;
            return guard.present_rgba8_letterboxed(
                width,
                height,
                rgba8,
                dst_rect,
                self.timeline_semaphore,
            );
        }
        Ok(self.timeline_semaphore)
    }
}

impl GraphicsDevice for Vulkan13Device {
    type Encoder = VulkanCommandEncoder;

    fn api(&self) -> BackendApi {
        BackendApi::Vulkan13
    }

    fn adapter_name(&self) -> &str {
        &self.adapter_name
    }

    fn capabilities(&self) -> DeviceCapabilities {
        self.capabilities
    }

    fn create_texture(&mut self, desc: &TextureDesc) -> Result<TextureHandle, RhiError> {
        if desc.width == 0 || desc.height == 0 {
            return Err(RhiError::InvalidDescriptorSlot);
        }
        Ok(self.textures.insert(desc.clone()))
    }

    fn create_buffer(&mut self, desc: &BufferDesc) -> Result<BufferHandle, RhiError> {
        if desc.size_bytes == 0 {
            return Err(RhiError::OutOfDeviceMemory);
        }
        Ok(self.buffers.insert(desc.clone()))
    }

    fn begin_frame(&mut self) -> Self::Encoder {
        VulkanCommandEncoder::default()
    }

    fn submit_and_present(&mut self, encoder: Self::Encoder) -> Result<u64, RhiError> {
        self.timeline_semaphore += 1;
        for (&label, &queue) in encoder.debug_labels.iter().zip(encoder.pass_queues.iter()) {
            self.breadcrumbs
                .record(self.timeline_semaphore, label, queue);
        }

        if let Some(hw) = &self.hardware {
            let mut guard = hw.lock().map_err(|_| RhiError::BackendInitFailed)?;
            return guard.submit_frame(self.timeline_semaphore);
        }

        let submit = VkTimelineSubmitInfo {
            pass_count: encoder.passes_recorded,
            image_barriers: encoder.image_memory_barriers + encoder.buffer_memory_barriers,
            ray_dispatches: encoder.ray_trace_dispatches,
            signal_semaphore_value: self.timeline_semaphore,
        };
        // SAFETY: `submit` is stack-allocated, initialized, and valid for the synchronous FFI call.
        let value = unsafe { vk_queue_submit2_ffi(std::ptr::addr_of!(submit)) };
        Ok(value)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use monorok_core::{Mat4, Vec3};
    use monorok_platform::{Win32Window, WindowConfig};
    use monorok_shader::{
        CameraUniforms, GpuMeshletBound, ShaderStage, ShaderTarget, SlangCompiler,
    };

    fn as_byte_slice<T: Copy>(val: &T) -> &[u8] {
        // SAFETY: `T` is `#[repr(C)]` POD (`CameraUniforms` / `[GpuMeshletBound; N]`) with no uninit padding
        // hazards for byte-wise GPU buffer upload over its valid lifetime.
        unsafe { std::slice::from_raw_parts(std::ptr::addr_of!(*val).cast::<u8>(), size_of::<T>()) }
    }

    #[repr(C, align(16))]
    #[derive(Clone, Copy)]
    struct TestSkinPal {
        curr: [Mat4; 16],
        prev: [Mat4; 16],
    }

    #[repr(C, align(16))]
    #[derive(Clone, Copy)]
    struct TestSkinVtx {
        pos: [f32; 3],
        pad: f32,
        idx: [u32; 4],
        w: [f32; 4],
    }

    #[repr(C, align(16))]
    #[derive(Clone, Copy)]
    struct TestVfxUni {
        grav: [f32; 3],
        dt: f32,
        orig: [f32; 3],
        drag: f32,
        curl_s: f32,
        curl_f: f32,
        floor_y: f32,
        rest: f32,
    }

    #[repr(C, align(16))]
    #[derive(Clone, Copy)]
    struct TestVfxPt {
        pos: [f32; 3],
        age: f32,
        vel: [f32; 3],
        life: f32,
    }

    #[allow(clippy::too_many_lines)]
    fn verify_live_m4_dag_and_restir(
        gpu: &mut Vulkan13Device,
        compiler: &mut SlangCompiler,
        shaders_dir: &std::path::Path,
        cam: &CameraUniforms,
    ) {
        let dag_spv = compiler
            .compile_file(
                &shaders_dir.join("dag_lod_select.slang"),
                Some(shaders_dir),
                "csSelectDagLod",
                ShaderStage::Compute,
                ShaderTarget::Spirv1_5,
            )
            .unwrap();
        let dag_nodes = [
            GpuMeshletBound {
                center: Vec3::ZERO,
                radius: 0.0,
                cone_axis: Vec3::ZERO,
                cone_cutoff_cos: 1.0,
            },
            GpuMeshletBound {
                center: Vec3::ZERO,
                radius: 1.0,
                cone_axis: Vec3::ZERO,
                cone_cutoff_cos: 10.0,
            },
        ];
        let dag_mask = gpu
            .execute_spirv_cull_pass(
                &dag_spv.bytecode,
                "csSelectDagLod",
                as_byte_slice(cam),
                as_byte_slice(&dag_nodes),
                2,
            )
            .unwrap();
        assert_eq!(dag_mask, vec![1, 0]);

        let restir_spv = compiler
            .compile_file(
                &shaders_dir.join("restir_di_gi.slang"),
                Some(shaders_dir),
                "csRestirResample",
                ShaderStage::Compute,
                ShaderTarget::Spirv1_5,
            )
            .unwrap();
        let lights = [
            GpuMeshletBound {
                center: Vec3::new(0.0, 1.0, 1.0),
                radius: 50.0,
                cone_axis: Vec3::ONE,
                cone_cutoff_cos: 0.35,
            },
            GpuMeshletBound {
                center: Vec3::new(0.0, 2.0, 1.0),
                radius: 25.0,
                cone_axis: Vec3::ONE,
                cone_cutoff_cos: 0.50,
            },
        ];
        let restir_milli_lux = gpu
            .execute_spirv_cull_pass(
                &restir_spv.bytecode,
                "csRestirResample",
                as_byte_slice(cam),
                as_byte_slice(&lights),
                2,
            )
            .unwrap();
        assert!(restir_milli_lux[0] > 1_000 && restir_milli_lux[1] > 1_000);
        if gpu.capabilities().timestamp_queries {
            let (vid, did, _drv) = gpu.pci_and_driver_ids();
            assert_ne!(vid, 0);
            assert_ne!(did, 0);
            let _ticks = gpu.last_compute_gpu_ticks();
        }

        // Live GPU Dual-Buffer Skinning (`gpu_skinning.slang`) & Curl-Noise VFX (`vfx_particles.slang`)!
        let skin_spv = compiler
            .compile_file(
                &shaders_dir.join("gpu_skinning.slang"),
                Some(shaders_dir),
                "csDualBufferSkinning",
                ShaderStage::Compute,
                ShaderTarget::Spirv1_5,
            )
            .unwrap();
        let mut curr_bones = [Mat4::IDENTITY; 16];
        curr_bones[1] = Mat4::from_scale_rotation_translation(
            Vec3::ONE,
            monorok_core::Quat::IDENTITY,
            Vec3::new(1.5, 0.0, 0.0),
        );
        let prev_bones = [Mat4::IDENTITY; 16];
        let pal = TestSkinPal {
            curr: curr_bones,
            prev: prev_bones,
        };
        let skin_verts = [TestSkinVtx {
            pos: [0.0, 1.0, 0.0],
            pad: 0.0,
            idx: [1, 0, 0, 0],
            w: [1.0, 0.0, 0.0, 0.0],
        }];
        let motion_mm = gpu
            .execute_spirv_cull_pass(
                &skin_spv.bytecode,
                "csDualBufferSkinning",
                as_byte_slice(&pal),
                as_byte_slice(&skin_verts),
                1,
            )
            .unwrap();
        assert_eq!(motion_mm, vec![1500]); // 1.500 m motion delta = 1500 mm!

        let vfx_spv = compiler
            .compile_file(
                &shaders_dir.join("vfx_particles.slang"),
                Some(shaders_dir),
                "csSimulateVfxParticles",
                ShaderStage::Compute,
                ShaderTarget::Spirv1_5,
            )
            .unwrap();
        let vfx_u = TestVfxUni {
            grav: [0.0, -9.81, 0.0],
            dt: 0.05,
            orig: [0.0; 3],
            drag: 0.1,
            curl_s: 1.5,
            curl_f: 1.0,
            floor_y: 0.0,
            rest: 0.5,
        };
        let vfx_pts = [
            TestVfxPt {
                pos: [0.0, 0.5, 0.0],
                age: 0.1,
                vel: [2.0, 1.0, 0.0],
                life: 2.0,
            },
            TestVfxPt {
                pos: [0.0, 0.5, 0.0],
                age: 1.98,
                vel: [1.0, 0.0, 0.0],
                life: 2.0,
            },
        ];
        let vfx_out = gpu
            .execute_spirv_cull_pass(
                &vfx_spv.bytecode,
                "csSimulateVfxParticles",
                as_byte_slice(&vfx_u),
                as_byte_slice(&vfx_pts),
                2,
            )
            .unwrap();
        assert_ne!(vfx_out[0] & 0x8000_0000, 0); // Particle 0 alive with non-zero speed!
        assert_eq!(vfx_out[1], 0); // Particle 1 expired cleanly (`1.98 + 0.05 >= 2.0`)!

        // Live GPU UI Quad & 3-Channel MSDF Vector Text Compositor (`ui_msdf_composite.slang`)!
        let ui_spv = compiler
            .compile_file(
                &shaders_dir.join("ui_msdf_composite.slang"),
                Some(shaders_dir),
                "csCompositeUiAndMsdf",
                ShaderStage::Compute,
                ShaderTarget::Spirv1_5,
            )
            .unwrap();
        let ui_uni: [u32; 4] = [32, 32, 1, 1];
        let ui_quad: [f32; 16] = [
            2.0, 2.0, 28.0, 28.0, // rectPx
            0.12, 0.24, 0.48, 0.90, // fillRgba
            0.90, 0.40, 0.15, 1.00, // borderRgba
            3.0, 1.5, 0.0, 0.0, // corner + border
        ];
        let ui_glyph: [f32; 12] = [
            8.0, 8.0, 16.0, 16.0, // rectPx
            0.0, 0.0, 1.0, 1.0, // uvRect
            1.0, 1.0, 1.0, 1.0, // white glyph
        ];
        let mut msdf_atlas = vec![64u8; 16 * 16 * 4]; // Outside (< 128)
        for y in 4..12 {
            for x in 4..12 {
                let off = (y * 16 + x) * 4;
                msdf_atlas[off..off + 4].copy_from_slice(&[220, 220, 220, 255]);
                // Inside (> 128)
            }
        }
        let mut target_rgba = vec![10u8; 32 * 32 * 4];
        gpu.execute_gpu_ui_msdf_pass(
            &ui_spv.bytecode,
            "csCompositeUiAndMsdf",
            32,
            32,
            16,
            16,
            &msdf_atlas,
            as_byte_slice(&ui_uni),
            as_byte_slice(&ui_quad),
            as_byte_slice(&ui_glyph),
            &mut target_rgba,
        )
        .unwrap();
        // Center pixel `(16, 16)` receives bright white MSDF glyph over blue button!
        let center_off = (16 * 32 + 16) * 4;
        assert!(target_rgba[center_off] > 200 && target_rgba[center_off + 2] > 200);
        // Panel interior pixel `(5, 16)` receives blue fill!
        let panel_off = (16 * 32 + 5) * 4;
        assert!(target_rgba[panel_off + 2] > target_rgba[panel_off]);

        // Live GPU Clipmap Terrain Splatting & Wind Foliage (`terrain_foliage.slang`)!
        let ter_spv = compiler
            .compile_file(
                &shaders_dir.join("terrain_foliage.slang"),
                Some(shaders_dir),
                "csEvaluateTerrainAndFoliage",
                ShaderStage::Compute,
                ShaderTarget::Spirv1_5,
            )
            .unwrap();
        let ter_uni: [f32; 12] = [
            0.0, 2.0, 0.0, 100.0, // cameraPos + maxDrawDist
            1.0, 0.0, 1.5, 12.0, // windDir + timeSecs + snowLineMeters
            40.0, 0.0, 0.0, 0.0, // outerRingRadius + pad
        ];
        let ter_samples: [f32; 16] = [
            0.0, 1.0, -10.0, 1.0, 0.0, 1.0, 0.0,
            0.5, // Near flat grass sample (`dist ~ 10 <= 100`)
            0.0, 1.0, -250.0, 1.0, 0.0, 1.0, 0.0,
            0.5, // Beyond maxDrawDist (`dist ~ 250 > 100`)
        ];
        let ter_out = gpu
            .execute_spirv_cull_pass(
                &ter_spv.bytecode,
                "csEvaluateTerrainAndFoliage",
                as_byte_slice(&ter_uni),
                as_byte_slice(&ter_samples),
                2,
            )
            .unwrap();
        assert_ne!(ter_out[0] & 0x8000_0000, 0); // Sample 0 visible with grass splat + wind sway!
        assert_eq!(ter_out[1], 0); // Sample 1 culled beyond draw distance!
    }

    #[allow(clippy::too_many_lines)]
    fn verify_live_solari_rt_and_svgf(
        gpu: &mut Vulkan13Device,
        compiler: &mut SlangCompiler,
        shaders_dir: &std::path::Path,
        cam: &CameraUniforms,
    ) {
        let svgf_spv = compiler
            .compile_file(
                &shaders_dir.join("solari_svgf_denoise.slang"),
                Some(shaders_dir),
                "csSvgfAtrousDenoise",
                ShaderStage::Compute,
                ShaderTarget::Spirv1_5,
            )
            .unwrap();
        let noisy = [
            GpuMeshletBound {
                center: Vec3::splat(2.0),
                radius: 4.0,
                cone_axis: Vec3::Z,
                cone_cutoff_cos: 0.4,
            },
            GpuMeshletBound {
                center: Vec3::splat(0.5),
                radius: 4.0,
                cone_axis: Vec3::Z,
                cone_cutoff_cos: 0.4,
            },
        ];
        let denoised = gpu
            .execute_spirv_cull_pass(
                &svgf_spv.bytecode,
                "csSvgfAtrousDenoise",
                as_byte_slice(cam),
                as_byte_slice(&noisy),
                2,
            )
            .unwrap();
        assert!(denoised[0] > 500 && denoised[1] > 500);

        let fsr_spv = compiler
            .compile_file(
                &shaders_dir.join("fsr_post_stack.slang"),
                Some(shaders_dir),
                "csFsrAndPostProcess",
                ShaderStage::Compute,
                ShaderTarget::Spirv1_5,
            )
            .unwrap();
        let fsr_rgba = gpu
            .execute_spirv_cull_pass(
                &fsr_spv.bytecode,
                "csFsrAndPostProcess",
                as_byte_slice(cam),
                as_byte_slice(&noisy),
                2,
            )
            .unwrap();
        assert_eq!(fsr_rgba[0] >> 24, 255);

        if gpu.capabilities().hardware_ray_tracing {
            let rq_spv = compiler
                .compile_file(
                    &shaders_dir.join("solari_rayquery.slang"),
                    Some(shaders_dir),
                    "csSolariRayQuery",
                    ShaderStage::Compute,
                    ShaderTarget::Spirv1_5,
                )
                .unwrap();
            let verts = [[-2.0, -2.0, 0.0], [2.0, -2.0, 0.0], [0.0, 2.0, 0.0]];
            let indices = [0u32, 1, 2];
            let probes = [
                GpuRayQueryProbe {
                    origin: [0.0, 0.0, 3.0],
                    t_min: 0.01,
                    direction: [0.0, 0.0, -1.0],
                    t_max: 10.0,
                },
                GpuRayQueryProbe {
                    origin: [5.0, 5.0, 3.0],
                    t_min: 0.01,
                    direction: [0.0, 0.0, -1.0],
                    t_max: 10.0,
                },
            ];
            let rt_vis = gpu
                .execute_hardware_ray_query_pass(
                    &rq_spv.bytecode,
                    "csSolariRayQuery",
                    &verts,
                    &indices,
                    &probes,
                )
                .unwrap();
            // Probe 0 hits the BLAS/TLAS triangle (0 = occluded), Probe 1 misses (1 = lit sky)!
            assert_eq!(rt_vis, vec![0, 1]);

            let fs_spv = compiler
                .compile_file(
                    &shaders_dir.join("solari_fullscreen_rt.slang"),
                    Some(shaders_dir),
                    "csSolariFullscreenRt",
                    ShaderStage::Compute,
                    ShaderTarget::Spirv1_5,
                )
                .unwrap();
            let fs_view = GpuFullscreenRtView {
                width: 32,
                height: 18,
                selected_custom_index: 1,
                fov_tan_half: (60.0_f32.to_radians() * 0.5).tan(),
                camera_eye: [0.0, 1.5, 5.0],
                aspect: 32.0 / 18.0,
                camera_forward: [0.0, -0.15, -0.988_686],
                pad0: 0.0,
                camera_right: [1.0, 0.0, 0.0],
                pad1: 0.0,
                camera_up: [0.0, 0.988_686, -0.15],
                pad2: 0.0,
                to_sun: [0.45, 0.78, 0.43],
                pad3: 0.0,
            };
            let fs_inst = [GpuRtInstanceDesc {
                transform_3x4: [
                    [1.5, 0.0, 0.0, 0.0],
                    [0.0, 1.5, 0.0, 1.0],
                    [0.0, 0.0, 1.5, 0.0],
                ],
                custom_index: 1,
            }];
            let rt_rgba = gpu
                .render_hardware_rt_frame(
                    &fs_spv.bytecode,
                    "csSolariFullscreenRt",
                    &fs_view,
                    &fs_inst,
                )
                .unwrap();
            assert_eq!(rt_rgba.len(), 32 * 18 * 4);
            // Center pixel hits the orange/gold-highlighted cube; top-left hits blue sky!
            let center_off = (9 * 32 + 16) * 4;
            assert!(rt_rgba[center_off] > rt_rgba[center_off + 2]);
            assert!(rt_rgba[2] > rt_rgba[0]);

            // Multi-mesh custom smooth-normal pyramid BLAS + metallic gold GGX PBR test (`REN-H02`..`REN-H06`).
            let pyramid_mesh = GpuRtMeshAsset {
                positions: vec![
                    [-1.2, 0.0, 1.2],
                    [1.2, 0.0, 1.2],
                    [1.2, 0.0, -1.2],
                    [-1.2, 0.0, -1.2],
                    [0.0, 2.2, 0.0],
                ],
                normals: vec![
                    [-0.5, 0.7, 0.5],
                    [0.5, 0.7, 0.5],
                    [0.5, 0.7, -0.5],
                    [-0.5, 0.7, -0.5],
                    [0.0, 1.0, 0.0],
                ],
                uvs: vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0], [0.5, 0.5]],
                indices: vec![0, 1, 4, 1, 2, 4, 2, 3, 4, 3, 0, 4],
            };
            let gold_mat = GpuRtMaterial {
                base_color: [1.0, 0.78, 0.28, 1.0],
                emissive: [0.05, 0.03, 0.0],
                metallic: 0.90,
                roughness: 0.22,
                checker_scale: 0.0,
                pad0: [0.0; 2],
            };
            let multi_rgba = gpu
                .render_hardware_rt_scene(
                    &fs_spv.bytecode,
                    "csSolariFullscreenRt",
                    &fs_view,
                    &[pyramid_mesh],
                    &[gold_mat],
                    &[GpuRtMeshInstance::stationary(
                        0,
                        0,
                        1,
                        [
                            [1.0, 0.0, 0.0, 0.0],
                            [0.0, 1.0, 0.0, 0.0],
                            [0.0, 0.0, 1.0, 0.0],
                        ],
                    )],
                )
                .unwrap();
            assert_eq!(multi_rgba.len(), 32 * 18 * 4);
            assert!(multi_rgba[center_off] > multi_rgba[center_off + 2]);
            if gpu.capabilities().mesh_shaders {
                assert!(gpu.hardware_mesh_shader_dispatch_ready());
            }
        }
    }

    #[test]
    fn vulkan13_timeline_semaphore_and_breadcrumbs_record_cleanly() {
        let mut dev = Vulkan13Device::default();
        let mut enc = dev.begin_frame();
        enc.begin_pass("HardwareRtgiPass", HardwareQueue::AsyncCompute);
        enc.dispatch_rays(1920, 1080);
        enc.end_pass();

        let timeline = dev.submit_and_present(enc).unwrap();
        assert_eq!(timeline, 1);
        assert_eq!(dev.api(), BackendApi::Vulkan13);
        let report = dev
            .breadcrumbs()
            .format_crash_report(dev.adapter_name(), RhiError::DeviceLost);
        assert!(report.contains("HardwareRtgiPass"));
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn live_vulkan13_gpu_executes_slang_spirv_cull_and_presents_win32_swapchain() {
        let Some(mut gpu) = Vulkan13Device::try_new_hardware(true) else {
            return;
        };
        assert!(gpu.is_hardware_backed());
        assert_ne!(gpu.adapter_name(), "");
        println!(
            "Connected live Vulkan 1.3 GPU: {} (validation={}, caps={:?})",
            gpu.adapter_name(),
            gpu.validation_layer_enabled(),
            gpu.capabilities()
        );

        // 1. Live Slang SPIR-V 1.5 compute execution on physical GPU (`visbuffer_cull.slang`).
        let mut compiler = SlangCompiler::discover();
        let (vid, did, drv) = gpu.pci_and_driver_ids();
        let shader_cache_dir = std::env::temp_dir().join("monorok_shader_cache");
        let _ = compiler.load_disk_cache(&shader_cache_dir, vid, did, drv);
        if compiler.is_available() {
            let shaders_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .parent()
                .unwrap()
                .parent()
                .unwrap()
                .join("shaders");
            let spv = compiler
                .compile_file(
                    &shaders_dir.join("visbuffer_cull.slang"),
                    Some(&shaders_dir),
                    "csCullMeshlets",
                    ShaderStage::Compute,
                    ShaderTarget::Spirv1_5,
                )
                .unwrap();

            let cam = CameraUniforms {
                clip_from_world: Mat4::IDENTITY,
                prev_clip_from_world: Mat4::IDENTITY,
                camera_world_pos: Vec3::new(0.0, 0.0, 5.0),
                exposure_ev100: 10.0,
            };
            // Cluster 0 faces camera (+Z normal toward camera at +5Z -> dot(toCluster=(0,0,-1), coneAxis=(0,0,1)) = -1 < 0.5 -> visible = 1!)
            // Cluster 1 faces strictly away (-Z normal away from camera -> dot((0,0,-1), (0,0,-1)) = +1 >= 0.5 -> culled = 0!)
            let bounds = [
                GpuMeshletBound {
                    center: Vec3::ZERO,
                    radius: 1.0,
                    cone_axis: Vec3::new(0.0, 0.0, 1.0),
                    cone_cutoff_cos: 0.5,
                },
                GpuMeshletBound {
                    center: Vec3::ZERO,
                    radius: 1.0,
                    cone_axis: Vec3::new(0.0, 0.0, -1.0),
                    cone_cutoff_cos: 0.5,
                },
            ];

            let vis = gpu
                .execute_spirv_cull_pass(
                    &spv.bytecode,
                    "csCullMeshlets",
                    as_byte_slice(&cam),
                    as_byte_slice(&bounds),
                    2,
                )
                .unwrap();
            assert_eq!(vis, vec![1, 0]);
            verify_live_m4_dag_and_restir(&mut gpu, &mut compiler, &shaders_dir, &cam);
            verify_live_solari_rt_and_svgf(&mut gpu, &mut compiler, &shaders_dir, &cam);
        }

        // 2. Live Win32 Swapchain (`VkWin32SurfaceKHR` + `VkSwapchainKHR`) 3-frame presentation!
        if cfg!(target_os = "windows") {
            let mut win = Win32Window::create(
                &WindowConfig {
                    title: "Monorok Vulkan 1.3 Swapchain Test".to_string(),
                    width: 640,
                    height: 360,
                    borderless_fullscreen: false,
                    dpi_scale_percent: 100,
                    hdr_scrgb: false,
                },
                false,
            )
            .unwrap();
            let mut raw = monorok_input::RawInputState::new();
            let _ = win.pump_messages(&mut raw);

            gpu.attach_surface(&SurfaceDesc {
                hinstance: win.hinstance(),
                hwnd: win.hwnd(),
                width: 640,
                height: 360,
                vsync: true,
                hdr_scrgb: false,
            })
            .unwrap();

            let sample_fb = vec![128u8; 64 * 36 * 4];
            for _ in 0..2 {
                let fence = gpu.present_rgba8_frame(64, 36, &sample_fb).unwrap();
                assert!(fence >= 1);
            }

            // 3. Complete v6.0 Zero-Alloc renderer GPU Pipeline + Zero-Copy Swapchain Presentation (`VulkanRenderer`)!
            if gpu.capabilities().hardware_ray_tracing && compiler.is_available() {
                let shaders_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                    .parent()
                    .unwrap()
                    .parent()
                    .unwrap()
                    .join("shaders");
                let photon_shader = compiler
                    .compile_file(
                        &shaders_dir.join("pbr_gi_post.slang"),
                        Some(&shaders_dir),
                        "csEmitCausticPhotons",
                        ShaderStage::Compute,
                        ShaderTarget::Spirv1_5,
                    )
                    .unwrap();
                let rt_shader = compiler
                    .compile_file(
                        &shaders_dir.join("pbr_gi_post.slang"),
                        Some(&shaders_dir),
                        "csPrimaryReStirGiVolumetrics",
                        ShaderStage::Compute,
                        ShaderTarget::Spirv1_5,
                    )
                    .unwrap();
                let hist_build = compiler
                    .compile_file(
                        &shaders_dir.join("pbr_gi_post.slang"),
                        Some(&shaders_dir),
                        "csBuildLuminanceHistogram",
                        ShaderStage::Compute,
                        ShaderTarget::Spirv1_5,
                    )
                    .unwrap();
                let hist_resolve = compiler
                    .compile_file(
                        &shaders_dir.join("pbr_gi_post.slang"),
                        Some(&shaders_dir),
                        "csResolveLuminanceHistogram",
                        ShaderStage::Compute,
                        ShaderTarget::Spirv1_5,
                    )
                    .unwrap();
                let atrous_shader = compiler
                    .compile_file(
                        &shaders_dir.join("pbr_gi_post.slang"),
                        Some(&shaders_dir),
                        "csSvgfAtrousWavelet",
                        ShaderStage::Compute,
                        ShaderTarget::Spirv1_5,
                    )
                    .unwrap();
                let post_shader = compiler
                    .compile_file(
                        &shaders_dir.join("pbr_gi_post.slang"),
                        Some(&shaders_dir),
                        "csSvgfTemporalAndCinematicPost",
                        ShaderStage::Compute,
                        ShaderTarget::Spirv1_5,
                    )
                    .unwrap();
                let ui_bin = compiler
                    .compile_file(
                        &shaders_dir.join("ui_msdf_composite.slang"),
                        Some(&shaders_dir),
                        "csBinUiTiles",
                        ShaderStage::Compute,
                        ShaderTarget::Spirv1_5,
                    )
                    .unwrap();
                let ui_shader = compiler
                    .compile_file(
                        &shaders_dir.join("ui_msdf_composite.slang"),
                        Some(&shaders_dir),
                        "csCompositeUiSpritesAndMsdf",
                        ShaderStage::Compute,
                        ShaderTarget::Spirv1_5,
                    )
                    .unwrap();

                let mut hi_packer = PbrAtlasPacker::new_high_res_256();
                // Add a bright cyan 2D HUD sprite texture into the high-res 256×256 atlas (`tile 7`)!
                let cyan_tex = [0u8, 230, 255, 255].repeat(16 * 16);
                let sprite_tile = hi_packer.add_rgba8_texture(16, 16, &cyan_tex);
                assert_eq!(hi_packer.tile_px(), 256);
                let (pbr_w, pbr_h, pbr_rgba) = hi_packer.build_atlas_rgba8();
                assert_eq!((pbr_w, pbr_h), (1024, 1024));

                let (sc_w, sc_h) = gpu.swapchain_extent().unwrap_or((64, 36));
                let floor_mesh = GpuRtMeshAsset {
                    positions: vec![
                        [-8.0, 0.0, 8.0],
                        [8.0, 0.0, 8.0],
                        [8.0, 0.0, -8.0],
                        [-8.0, 0.0, -8.0],
                    ],
                    normals: vec![[0.0, 1.0, 0.0]; 4],
                    uvs: vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
                    indices: vec![0, 1, 2, 0, 2, 3],
                };
                let deform_prism = GpuRtMeshAsset {
                    positions: vec![[-1.0, 0.1, 0.8], [1.0, 0.1, 0.8], [0.0, 1.8, 0.0]],
                    normals: vec![[0.0, 0.5, 0.866]; 3],
                    uvs: vec![[0.0, 0.0], [1.0, 0.0], [0.5, 1.0]],
                    indices: vec![0, 1, 2],
                };
                let clearcoat_gold = GpuMaterial {
                    base_color: [0.95, 0.78, 0.32, 1.0],
                    emissive_metallic: [0.02, 0.01, 0.0, 0.85],
                    rough_uv_cutoff_coat: [0.22, 2.0, 0.0, 0.80],
                    coat_rough_sheen_subsurf: [0.08, 0.35, 0.15, 0.10],
                    tiles: [
                        3,
                        1,
                        2,
                        pack_material_optical_flags(false, 0.65, 440.0, 0.0),
                    ],
                    splat_detail_tiles: [0; 4],
                    splat_params: [0.0; 4],
                };
                let msdf_dummy = vec![220u8; 16 * 16 * 4];
                let mut renderer_pipe = gpu
                    .create_renderer(&RendererInitDesc {
                        photon_spirv: &photon_shader.bytecode,
                        photon_entry: "csEmitCausticPhotons",
                        rt_spirv: &rt_shader.bytecode,
                        rt_entry: "csPrimaryReStirGiVolumetrics",
                        hist_build_spirv: &hist_build.bytecode,
                        hist_build_entry: "csBuildLuminanceHistogram",
                        hist_resolve_spirv: &hist_resolve.bytecode,
                        hist_resolve_entry: "csResolveLuminanceHistogram",
                        atrous_spirv: Some(&atrous_shader.bytecode),
                        atrous_entry: "csSvgfAtrousWavelet",
                        post_spirv: &post_shader.bytecode,
                        post_entry: "csSvgfTemporalAndCinematicPost",
                        ui_bin_spirv: &ui_bin.bytecode,
                        ui_bin_entry: "csBinUiTiles",
                        ui_spirv: &ui_shader.bytecode,
                        ui_entry: "csCompositeUiSpritesAndMsdf",
                        width: sc_w,
                        height: sc_h,
                        meshes: &[floor_mesh.clone(), deform_prism.clone()],
                        deformable_flags: &[false, true],
                        opaque_flags: &[true, true],
                        materials: &[clearcoat_gold],
                        pbr_atlas_w: pbr_w,
                        pbr_atlas_h: pbr_h,
                        pbr_atlas_tile_px: hi_packer.tile_px(),
                        pbr_atlas_rgba8: &pbr_rgba,
                        msdf_atlas_w: 16,
                        msdf_atlas_h: 16,
                        msdf_atlas_rgba8: &msdf_dummy,
                    })
                    .unwrap();
                assert_eq!(renderer_pipe.in_flight_ring_size(), FRAMES_IN_FLIGHT);
                assert_eq!(renderer_pipe.per_frame_vk_allocations(), 0);
                assert!(renderer_pipe.atlas_mip_levels() >= 4);

                let vp = Mat4::perspective_infinite_reverse_z_rh(
                    60.0_f32.to_radians(),
                    (sc_w as f32) / (sc_h as f32),
                    0.05,
                );
                let frame_uniforms = GpuFrameUniforms {
                    view_proj: vp.cols,
                    prev_view_proj: vp.cols,
                    camera_eye_fov: [0.0, 2.2, 5.0, (60.0_f32.to_radians() * 0.5).tan()],
                    camera_forward_aspect: [0.0, -0.38, -0.925, (sc_w as f32) / (sc_h as f32)],
                    camera_right_exposure: [1.0, 0.0, 0.0, 0.25],
                    camera_up_time: [0.0, 0.925, -0.38, 0.5],
                    sun_dir_lux: [0.35, 0.82, 0.45, 2.8],
                    sun_color_fog_density: [1.0, 0.95, 0.86, 0.005],
                    fog_params: [0.08, 0.62, 0.85, 1.0],
                    post_params0: [0.22, 0.001, 0.20, 0.004],
                    post_params1: [5.0, 0.15, 0.25, 1.0],
                    fog_color_start: [0.0; 4],
                    color_grade_params: [0.0, 1.0, 1.0, 0.0],
                    counts_and_flags: [
                        sc_w,
                        sc_h,
                        0,
                        GpuFrameUniforms::FLAG_ENABLE_RT_REFLECTIONS
                            | GpuFrameUniforms::FLAG_ENABLE_VOLUMETRIC_GOD_RAYS
                            | GpuFrameUniforms::FLAG_ENABLE_AUTO_EXPOSURE
                            | GpuFrameUniforms::FLAG_ENABLE_TAA_JITTER,
                    ],
                    ..GpuFrameUniforms::default()
                };
                let frame_lights = [
                    GpuPunctualLight::point(
                        Vec3::new(-1.5, 2.0, 0.0),
                        Vec3::new(1.0, 0.6, 0.2),
                        18.0,
                        14.0,
                        0.08,
                        true,
                    ),
                    GpuPunctualLight::spot(
                        Vec3::new(1.5, 3.0, 1.0),
                        Vec3::new(-0.3, -0.9, -0.2),
                        Vec3::new(0.3, 0.7, 1.0),
                        28.0,
                        18.0,
                        0.25,
                        0.55,
                        0.06,
                        true,
                    ),
                ];
                let surface_stamps = [GpuPhysicsSurfaceStamp {
                    pos_radius: [0.0, 0.0, 0.0, 2.5],
                    age_strength_kind: [0.35, 0.9, 0.0, 0.0],
                }];
                let sprite_quad: [f32; 16] = [
                    4.0,
                    4.0,
                    24.0,
                    24.0, // rectPx
                    1.0,
                    1.0,
                    1.0,
                    1.0, // tint
                    0.0,
                    0.0,
                    1.0,
                    1.0, // uvRect
                    0.0,
                    0.0,
                    1.0,
                    sprite_tile as f32, // mode = 1.0 (textured sprite), tile = sprite_tile
                ];
                let frame_instances = [
                    GpuRtMeshInstance::stationary(
                        0,
                        0,
                        1,
                        [
                            [1.0, 0.0, 0.0, 0.0],
                            [0.0, 1.0, 0.0, 0.0],
                            [0.0, 0.0, 1.0, 0.0],
                        ],
                    ),
                    GpuRtMeshInstance {
                        mesh_index: 1,
                        material_index: 0,
                        custom_id: 2,
                        cast_shadows: true,
                        force_opaque: true,
                        transform_3x4: [
                            [1.0, 0.0, 0.0, 0.25],
                            [0.0, 1.0, 0.0, 0.0],
                            [0.0, 0.0, 1.0, 0.0],
                        ],
                        prev_transform_3x4: [
                            [1.0, 0.0, 0.0, 0.0],
                            [0.0, 1.0, 0.0, 0.0],
                            [0.0, 0.0, 1.0, 0.0],
                        ],
                    },
                ];

                // Frame 0: Zero-copy present (`readback_rgba: false` -> `Ok(None)`, zero CPU pixel copy!).
                let zero_copy_res = renderer_pipe
                    .render_frame(&RendererFrameDesc {
                        uniforms: &frame_uniforms,
                        instances: &frame_instances,
                        lights: &frame_lights,
                        surface_stamps: &surface_stamps,
                        ui_quad_count: 1,
                        ui_quads_bytes: as_byte_slice(&sprite_quad),
                        ui_glyph_count: 0,
                        ui_glyphs_bytes: &[],
                        overlay_rgba: None,
                        present_to_swapchain: true,
                        readback_rgba: false,
                    })
                    .unwrap();
                assert!(zero_copy_res.is_none());
                assert_eq!(renderer_pipe.zero_copy_presents(), 1);

                // Dual-skinned deformable BLAS refit with previous-frame vertex positions!
                let refits = renderer_pipe
                    .refit_deformable_blas_with_prev(
                        1,
                        &[[-1.0, 0.1, 0.8], [1.0, 0.1, 0.8], [0.15, 2.0, 0.0]],
                        &[[-1.0, 0.1, 0.8], [1.0, 0.1, 0.8], [0.0, 1.8, 0.0]],
                        &[[0.0, 0.5, 0.866]; 3],
                    )
                    .unwrap();
                assert_eq!(refits, 1);

                // Frame 1: Temporal-First + Multi-Pass À-Trous SVGF + ReSTIR GI + 16×16 Tiled UI + readback!
                let readback_rgba = renderer_pipe
                    .render_frame(&RendererFrameDesc {
                        uniforms: &frame_uniforms,
                        instances: &frame_instances,
                        lights: &frame_lights,
                        surface_stamps: &surface_stamps,
                        ui_quad_count: 1,
                        ui_quads_bytes: as_byte_slice(&sprite_quad),
                        ui_glyph_count: 0,
                        ui_glyphs_bytes: &[],
                        overlay_rgba: None,
                        present_to_swapchain: true,
                        readback_rgba: true,
                    })
                    .unwrap()
                    .unwrap();
                assert_eq!(readback_rgba.len(), (sc_w * sc_h * 4) as usize);
                // Pixel `(12, 12)` inside the `(4..28, 4..28)` cyan textured sprite has high B & G and low R!
                let sp_off = ((12 * sc_w + 12) as usize) * 4;
                assert!(readback_rgba[sp_off + 2] > 200 && readback_rgba[sp_off + 1] > 180);
                assert!(readback_rgba[sp_off] < 40);
                assert_eq!(renderer_pipe.frames_rendered(), 2);
                assert_eq!(renderer_pipe.zero_copy_presents(), 2);

                // Frame 2: Live in-place Cauchy dispersive glass update (`memcpy` without BLAS rebuild!)
                // + procedural GPU weather (`SnowBlizzard`) + stylized Painterly Kuwahara resolve!
                let crystal_glass = GpuMaterial {
                    base_color: [0.95, 0.98, 1.0, 0.06],
                    emissive_metallic: [0.0, 0.0, 0.0, 0.0],
                    rough_uv_cutoff_coat: [0.03, 1.0, 0.0, 1.0],
                    coat_rough_sheen_subsurf: [0.03, 0.4, 0.0, 1.58],
                    tiles: [
                        PbrAtlasPacker::TILE_WHITE_ALBEDO,
                        1,
                        2,
                        pack_material_optical_flags(false, 0.35, 480.0, 0.85),
                    ],
                    splat_detail_tiles: [0; 4],
                    splat_params: [0.0; 4],
                };
                renderer_pipe.update_materials(&[crystal_glass]).unwrap();
                let mut weather_uni = frame_uniforms;
                weather_uni.counts_and_flags[3] |= WeatherMode::SnowBlizzard.pack_flags(0.85);
                weather_uni.post_params1[3] =
                    (1u32 + (ArtStyleMode::PainterlyKuwahara as u32) * 4) as f32;
                let mut ov_pixels = vec![0u8; 8 * 8 * 4];
                for px in ov_pixels.chunks_exact_mut(4) {
                    px.copy_from_slice(&[240, 32, 220, 255]);
                }
                renderer_pipe
                    .queue_pbr_atlas_tile_update(sprite_tile, 8, 8, &ov_pixels)
                    .unwrap();
                let weather_rgba = renderer_pipe
                    .render_frame(&RendererFrameDesc {
                        uniforms: &weather_uni,
                        instances: &frame_instances,
                        lights: &frame_lights,
                        surface_stamps: &surface_stamps,
                        ui_quad_count: 0,
                        ui_quads_bytes: &[],
                        ui_glyph_count: 0,
                        ui_glyphs_bytes: &[],
                        overlay_rgba: Some(RendererOverlayDesc {
                            width: 8,
                            height: 8,
                            dst_rect: [0, 0, 16, 16],
                            letterbox_bars: false,
                            rgba8: &ov_pixels,
                        }),
                        present_to_swapchain: false,
                        readback_rgba: true,
                    })
                    .unwrap()
                    .unwrap();
                assert_eq!(weather_rgba.len(), (sc_w * sc_h * 4) as usize);
                let ov_off = ((4 * sc_w + 4) as usize) * 4;
                assert!(weather_rgba[ov_off] > 200 && weather_rgba[ov_off + 2] > 180);
                assert!(weather_rgba[ov_off + 1] < 60);
                assert_eq!(renderer_pipe.frames_rendered(), 3);

                // Frame 3: Fast in-place `resize_attachments(96, 54)` without rebuilding BLASes, atlases, or PSOs!
                renderer_pipe.resize_attachments(96, 54).unwrap();
                assert_eq!(renderer_pipe.extent(), (96, 54));
                assert_eq!(renderer_pipe.resizes_executed(), 1);
                let mut resized_uni = frame_uniforms;
                resized_uni.counts_and_flags[0] = 96;
                resized_uni.counts_and_flags[1] = 54;
                resized_uni.counts_and_flags[3] |= GpuFrameUniforms::FLAG_CAMERA_CUT_RESET;
                let resized_rgba = renderer_pipe
                    .render_frame(&RendererFrameDesc {
                        uniforms: &resized_uni,
                        instances: &frame_instances,
                        lights: &frame_lights,
                        surface_stamps: &surface_stamps,
                        ui_quad_count: 0,
                        ui_quads_bytes: &[],
                        ui_glyph_count: 0,
                        ui_glyphs_bytes: &[],
                        overlay_rgba: None,
                        present_to_swapchain: false,
                        readback_rgba: true,
                    })
                    .unwrap()
                    .unwrap();
                assert_eq!(resized_rgba.len(), 96 * 54 * 4);
                assert_eq!(renderer_pipe.frames_rendered(), 4);

                // Frame 4: Validate hardware `BC7_UNORM_BLOCK` `2D_ARRAY` bindless upload + GPU compute skinning & Reverse-Z Hi-Z!
                let bc7_layers = vec![
                    vec![(8, 8, vec![0xAAu8; 64]), (4, 4, vec![0x55u8; 16])],
                    vec![(8, 8, vec![0xCCu8; 64]), (4, 4, vec![0x33u8; 16])],
                ];
                let bc7_vram = gpu
                    .validate_bc7_bindless_2d_array(8, 8, &bc7_layers)
                    .unwrap();
                assert!(bc7_vram > 0);
                let mut bc7_ring = gpu.create_bc7_material_array(8, 8, 2, 8).unwrap();
                bc7_ring.upload_layer_mips(0, &bc7_layers[0]).unwrap();
                bc7_ring.upload_layer_mips(1, &bc7_layers[1]).unwrap();
                assert_eq!(bc7_ring.uploaded_layers(), 2);
                assert!(bc7_ring.vram_bytes() > 0);

                // Validate zero-stall inline mesh + BLAS streaming on `VulkanRenderer` (`0` `vkQueueWaitIdle`!)
                let streamed_tri = GpuRtMeshAsset {
                    positions: vec![[-0.2, 0.2, -2.2], [0.2, 0.2, -2.2], [0.0, 0.5, -2.2]],
                    normals: vec![[0.0, 0.0, 1.0]; 3],
                    uvs: vec![[0.0, 0.0], [1.0, 0.0], [0.5, 1.0]],
                    indices: vec![0, 1, 2],
                };
                renderer_pipe
                    .append_meshes(&[streamed_tri], &[false], &[true])
                    .unwrap();
                let _ = renderer_pipe
                    .render_frame(&RendererFrameDesc {
                        uniforms: &resized_uni,
                        instances: &frame_instances,
                        lights: &frame_lights,
                        surface_stamps: &surface_stamps,
                        ui_quad_count: 0,
                        ui_quads_bytes: &[],
                        ui_glyph_count: 0,
                        ui_glyphs_bytes: &[],
                        overlay_rgba: None,
                        present_to_swapchain: false,
                        readback_rgba: false,
                    })
                    .unwrap();
                assert_eq!(renderer_pipe.mesh_streams_executed(), 1);

                let skin_slang = shaders_dir.join("gpu_skinning.slang");
                let skin_spv = compiler
                    .compile_file(
                        &skin_slang,
                        Some(&shaders_dir),
                        "csSkinVertices",
                        monorok_shader::ShaderStage::Compute,
                        monorok_shader::ShaderTarget::Spirv1_5,
                    )
                    .unwrap();
                let hiz_spv = compiler
                    .compile_file(
                        &skin_slang,
                        Some(&shaders_dir),
                        "csDownsampleHiZMip",
                        monorok_shader::ShaderStage::Compute,
                        monorok_shader::ShaderTarget::Spirv1_5,
                    )
                    .unwrap();
                let bind_v = [GpuBindSkinVertex {
                    position: [1.0, 2.0, 3.0],
                    u: 0.5,
                    normal: [0.0, 1.0, 0.0],
                    v: 0.5,
                    bone_indices: [0, 0, 0, 0],
                    bone_weights: [1.0, 0.0, 0.0, 0.0],
                }];
                let bone_curr = [[
                    [1.0, 0.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0, 0.0],
                    [0.0, 0.0, 1.0, 0.0],
                    [4.0, -1.0, 2.0, 1.0],
                ]];
                let bone_prev = [[
                    [1.0, 0.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0, 0.0],
                    [0.0, 0.0, 1.0, 0.0],
                    [0.0, 0.0, 0.0, 1.0],
                ]];
                let rev_z_src = [
                    0.9, 0.7, 0.8, 0.6, 0.5, 0.25, 0.95, 0.4, 0.8, 0.6, 0.3, 0.12, 0.7, 0.5, 0.4,
                    0.9,
                ];
                let (skinned_pos, hiz_mip) = gpu
                    .execute_gpu_skinning_and_hiz_pass(
                        &skin_spv.bytecode,
                        &hiz_spv.bytecode,
                        &bind_v,
                        &bone_curr,
                        &bone_prev,
                        &rev_z_src,
                        4,
                        4,
                    )
                    .unwrap();
                assert!((skinned_pos[0][0] - 5.0).abs() < 1e-4);
                assert!((skinned_pos[0][1] - 1.0).abs() < 1e-4);
                assert!((skinned_pos[0][2] - 5.0).abs() < 1e-4);
                assert_eq!(hiz_mip.len(), 4);
                assert!((hiz_mip[0] - 0.25).abs() < 1e-5);
                assert!((hiz_mip[3] - 0.12).abs() < 1e-5);

                // Frame 5: Validate zero-RT-extension GPU `Modern` Visibility64 + Hi-Z + PBR rasterizer!
                let mod_slang = shaders_dir.join("modern_vis64_pbr_raster.slang");
                let mc = compiler
                    .compile_file(
                        &mod_slang,
                        Some(&shaders_dir),
                        "csClearModernVisBuffers",
                        monorok_shader::ShaderStage::Compute,
                        monorok_shader::ShaderTarget::Spirv1_5,
                    )
                    .unwrap();
                let md = compiler
                    .compile_file(
                        &mod_slang,
                        Some(&shaders_dir),
                        "csRasterDepthPrepass",
                        monorok_shader::ShaderStage::Compute,
                        monorok_shader::ShaderTarget::Spirv1_5,
                    )
                    .unwrap();
                let mv = compiler
                    .compile_file(
                        &mod_slang,
                        Some(&shaders_dir),
                        "csRasterVis64Write",
                        monorok_shader::ShaderStage::Compute,
                        monorok_shader::ShaderTarget::Spirv1_5,
                    )
                    .unwrap();
                let mh = compiler
                    .compile_file(
                        &mod_slang,
                        Some(&shaders_dir),
                        "csBuildModernHiZMip",
                        monorok_shader::ShaderStage::Compute,
                        monorok_shader::ShaderTarget::Spirv1_5,
                    )
                    .unwrap();
                let ms = compiler
                    .compile_file(
                        &mod_slang,
                        Some(&shaders_dir),
                        "csShadeModernVis64PbrAndPost",
                        monorok_shader::ShaderStage::Compute,
                        monorok_shader::ShaderTarget::Spirv1_5,
                    )
                    .unwrap();
                let mtp0 = compiler
                    .compile_file(
                        &mod_slang,
                        Some(&shaders_dir),
                        "csClassifyMeshletsPhase1",
                        monorok_shader::ShaderStage::Compute,
                        monorok_shader::ShaderTarget::Spirv1_5,
                    )
                    .unwrap();
                let mtp1 = compiler
                    .compile_file(
                        &mod_slang,
                        Some(&shaders_dir),
                        "csBinCompactedPhase1",
                        monorok_shader::ShaderStage::Compute,
                        monorok_shader::ShaderTarget::Spirv1_5,
                    )
                    .unwrap();
                let mtp2 = compiler
                    .compile_file(
                        &mod_slang,
                        Some(&shaders_dir),
                        "csClearPhase2TileBins",
                        monorok_shader::ShaderStage::Compute,
                        monorok_shader::ShaderTarget::Spirv1_5,
                    )
                    .unwrap();
                let mtp3 = compiler
                    .compile_file(
                        &mod_slang,
                        Some(&shaders_dir),
                        "csRetestAndBinPhase2",
                        monorok_shader::ShaderStage::Compute,
                        monorok_shader::ShaderTarget::Spirv1_5,
                    )
                    .unwrap();
                let mtp4 = compiler
                    .compile_file(
                        &mod_slang,
                        Some(&shaders_dir),
                        "csRasterVis64MergePhase2",
                        monorok_shader::ShaderStage::Compute,
                        monorok_shader::ShaderTarget::Spirv1_5,
                    )
                    .unwrap();
                let prism_pos_clone = deform_prism.positions.clone();
                let mut modern_pipe = gpu
                    .create_modern_raster_pipeline(&ModernRasterInitDesc {
                        clear_spirv: &mc.bytecode,
                        clear_entry: "csClearModernVisBuffers",
                        depth_spirv: &md.bytecode,
                        depth_entry: "csRasterDepthPrepass",
                        vis64_spirv: &mv.bytecode,
                        vis64_entry: "csRasterVis64Write",
                        hiz_spirv: &mh.bytecode,
                        hiz_entry: "csBuildModernHiZMip",
                        shade_spirv: &ms.bytecode,
                        shade_entry: "csShadeModernVis64PbrAndPost",
                        ui_bin_spirv: &ui_bin.bytecode,
                        ui_bin_entry: "csBinUiTiles",
                        ui_spirv: &ui_shader.bytecode,
                        ui_entry: "csCompositeUiSpritesAndMsdf",
                        width: 96,
                        height: 54,
                        meshes: &[floor_mesh, deform_prism],
                        deformable_flags: &[false, true],
                        materials: &[clearcoat_gold],
                        pbr_atlas_w: pbr_w,
                        pbr_atlas_h: pbr_h,
                        pbr_atlas_tile_px: hi_packer.tile_px(),
                        pbr_atlas_rgba8: &pbr_rgba,
                        msdf_atlas_w: 16,
                        msdf_atlas_h: 16,
                        msdf_atlas_rgba8: &msdf_dummy,
                    })
                    .unwrap();
                modern_pipe
                    .enable_two_phase_indirect_culling(
                        &mtp0.bytecode,
                        &mtp1.bytecode,
                        &mtp2.bytecode,
                        &mtp3.bytecode,
                        &mtp4.bytecode,
                    )
                    .unwrap();
                assert!(modern_pipe.has_two_phase_indirect_culling());
                let mod_rgba = modern_pipe
                    .render_frame(&RendererFrameDesc {
                        uniforms: &resized_uni,
                        instances: &frame_instances,
                        lights: &frame_lights,
                        surface_stamps: &surface_stamps,
                        ui_quad_count: 0,
                        ui_quads_bytes: &[],
                        ui_glyph_count: 0,
                        ui_glyphs_bytes: &[],
                        overlay_rgba: None,
                        present_to_swapchain: false,
                        readback_rgba: true,
                    })
                    .unwrap()
                    .unwrap();
                assert_eq!(mod_rgba.len(), 96 * 54 * 4);
                let (vis_hits, mod_hiz) = modern_pipe.readback_vis64_and_hiz().unwrap();
                assert!(vis_hits > 100);
                assert_eq!(mod_hiz.len(), 48 * 27);
                assert!(mod_rgba
                    .chunks_exact(4)
                    .any(|px| px[0] > 20 || px[1] > 20 || px[2] > 20));
                assert_eq!(modern_pipe.mesh_count(), 2);
                assert!(modern_pipe.ui_tile_capacity() >= 4);

                // Verify zero-readback `csSkinModernVerticesBatch` inline GPU skinning on `Modern` tier!
                let mod_skin_spv = compiler
                    .compile_file(
                        &skin_slang,
                        Some(&shaders_dir),
                        "csSkinModernVerticesBatch",
                        monorok_shader::ShaderStage::Compute,
                        monorok_shader::ShaderTarget::Spirv1_5,
                    )
                    .unwrap();
                modern_pipe
                    .enable_gpu_skinning(&mod_skin_spv.bytecode)
                    .unwrap();
                assert!(modern_pipe.has_gpu_skinning());
                let prism_bind_verts: Vec<GpuBindSkinVertex> = prism_pos_clone
                    .iter()
                    .copied()
                    .map(|pos| GpuBindSkinVertex {
                        position: pos,
                        u: 0.5,
                        normal: [0.0, 1.0, 0.0],
                        v: 0.5,
                        bone_indices: [0, 0, 0, 0],
                        bone_weights: [1.0, 0.0, 0.0, 0.0],
                    })
                    .collect();
                modern_pipe
                    .register_mesh_skin_bind(1, &prism_bind_verts)
                    .unwrap();
                modern_pipe
                    .queue_gpu_skin_dispatch(
                        1,
                        &[[
                            [1.0, 0.0, 0.0, 0.0],
                            [0.0, 1.0, 0.0, 0.0],
                            [0.0, 0.0, 1.0, 0.0],
                            [0.0, 0.1, 0.0, 1.0],
                        ]],
                    )
                    .unwrap();

                // Append an occluded triangle beneath `floor_mesh` (`y = 0`) AND an off-frustum
                // meshlet behind the camera (`z = +9.0`) to validate GPU meshlet frustum + temporal `Hi-Z` culling (`REN-M01`)!
                let streamed_tri = GpuRtMeshAsset {
                    positions: vec![
                        [-0.15, -0.90, -2.4],
                        [0.15, -0.90, -2.4],
                        [0.0, -0.75, -2.4],
                    ],
                    normals: vec![[0.0, 1.0, 0.0]; 3],
                    uvs: vec![[0.0, 0.0], [1.0, 0.0], [0.5, 1.0]],
                    indices: vec![0, 1, 2],
                };
                modern_pipe
                    .append_meshes(&[streamed_tri.clone(), streamed_tri], &[false, false])
                    .unwrap();
                assert_eq!(modern_pipe.mesh_count(), 4);
                assert!(modern_pipe.meshlet_count() >= 4);

                let mut mod_inst_hiz = frame_instances.to_vec();
                let id_3x4 = [
                    [1.0, 0.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0, 0.0],
                    [0.0, 0.0, 1.0, 0.0],
                ];
                let behind_cam_3x4 = [
                    [1.0, 0.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0, 0.0],
                    [0.0, 0.0, 1.0, 12.0],
                ];
                for inst in &mut mod_inst_hiz {
                    inst.prev_transform_3x4 = inst.transform_3x4;
                }
                mod_inst_hiz.push(GpuRtMeshInstance {
                    mesh_index: 2,
                    material_index: 0,
                    custom_id: 9,
                    cast_shadows: false,
                    force_opaque: true,
                    transform_3x4: id_3x4,
                    prev_transform_3x4: id_3x4,
                });
                mod_inst_hiz.push(GpuRtMeshInstance {
                    mesh_index: 3,
                    material_index: 0,
                    custom_id: 10,
                    cast_shadows: false,
                    force_opaque: true,
                    transform_3x4: behind_cam_3x4,
                    prev_transform_3x4: behind_cam_3x4,
                });
                let mut coherent_uni = resized_uni;
                coherent_uni.counts_and_flags[3] &= !GpuFrameUniforms::FLAG_CAMERA_CUT_RESET;
                // Warmup pass executes GPU batch skinning and builds coherent `gHiZMip1`:
                let _ = modern_pipe
                    .render_frame(&RendererFrameDesc {
                        uniforms: &coherent_uni,
                        instances: &mod_inst_hiz,
                        lights: &frame_lights,
                        surface_stamps: &surface_stamps,
                        ui_quad_count: 0,
                        ui_quads_bytes: &[],
                        ui_glyph_count: 0,
                        ui_glyphs_bytes: &[],
                        overlay_rgba: None,
                        present_to_swapchain: false,
                        readback_rgba: false,
                    })
                    .unwrap();
                assert_eq!(modern_pipe.gpu_skin_dispatches_executed(), 1);
                assert_eq!(modern_pipe.mesh_streams_executed(), 1);
                // Coherent frame 2 culls off-frustum & occluded meshlets via GPU cluster culling + `gHiZMip1`:
                let _ = modern_pipe
                    .render_frame(&RendererFrameDesc {
                        uniforms: &coherent_uni,
                        instances: &mod_inst_hiz,
                        lights: &frame_lights,
                        surface_stamps: &surface_stamps,
                        ui_quad_count: 0,
                        ui_quads_bytes: &[],
                        ui_glyph_count: 0,
                        ui_glyphs_bytes: &[],
                        overlay_rgba: None,
                        present_to_swapchain: false,
                        readback_rgba: false,
                    })
                    .unwrap();
                let occ_cnt = modern_pipe.readback_occluded_tris().unwrap();
                assert!(
                    occ_cnt >= 1,
                    "expected temporal Hi-Z to cull occluded meshlet/triangle"
                );
                let culled_mls = modern_pipe.readback_culled_meshlets().unwrap();
                assert!(
                    culled_mls >= 2,
                    "expected GPU meshlet culler to reject off-frustum + Hi-Z occluded meshlets (got {culled_mls})"
                );
                assert!(
                    modern_pipe.indirect_dispatches_executed() >= 3,
                    "expected GPU vkCmdDispatchIndirect execution across Phase 1 & Phase 2"
                );
                // Frame 3: Move foreground occluders (`floor_mesh` + `deform_prism`) away (`x = +50.0`)
                // and verify Two-Phase Hi-Z rescues `streamed_tri` in the SAME frame with zero 1-frame popping!
                let saved_floor_tf = mod_inst_hiz[0].transform_3x4;
                let saved_prism_tf = mod_inst_hiz[1].transform_3x4;
                mod_inst_hiz[0].transform_3x4[0][3] = 50.0;
                mod_inst_hiz[1].transform_3x4[0][3] = 50.0;
                let _ = modern_pipe
                    .render_frame(&RendererFrameDesc {
                        uniforms: &coherent_uni,
                        instances: &mod_inst_hiz,
                        lights: &frame_lights,
                        surface_stamps: &surface_stamps,
                        ui_quad_count: 0,
                        ui_quads_bytes: &[],
                        ui_glyph_count: 0,
                        ui_glyphs_bytes: &[],
                        overlay_rgba: None,
                        present_to_swapchain: false,
                        readback_rgba: false,
                    })
                    .unwrap();
                let rescued_mls = modern_pipe.readback_disoccluded_meshlets().unwrap();
                assert!(
                    rescued_mls >= 1,
                    "expected Two-Phase Hi-Z Phase 2 re-test to rescue disoccluded meshlet in the same frame (got {rescued_mls})"
                );
                mod_inst_hiz[0].transform_3x4 = saved_floor_tf;
                mod_inst_hiz[1].transform_3x4 = saved_prism_tf;
                let _ = compiler.save_disk_cache(&shader_cache_dir, vid, did, drv);
                let gpu_timings = renderer_pipe.last_gpu_timings();
                assert!(
                    gpu_timings.total_gpu_ms > 0.0 && !gpu_timings.modern_tier_active,
                    "expected positive Vulkan renderer hardware GPU pass timestamp telemetry: {gpu_timings:?}"
                );
                let mod_timings = modern_pipe.last_gpu_timings();
                assert!(
                    mod_timings.total_gpu_ms > 0.0 && mod_timings.modern_tier_active,
                    "expected positive Vulkan Modern hardware GPU pass timestamp telemetry: {mod_timings:?}"
                );

                // Validate dynamic sub-native `FSR 1.0 EASU + RCAS` GPU upsampling (`0.67x -> 1.0x`) on both tiers!
                let fsr_up_spv = compiler
                    .compile_file(
                        &shaders_dir.join("temporal_upscale_fsr.slang"),
                        Some(&shaders_dir),
                        "csFsrEasuRcasUpscale",
                        monorok_shader::ShaderStage::Compute,
                        monorok_shader::ShaderTarget::Spirv1_5,
                    )
                    .unwrap();
                renderer_pipe
                    .enable_fsr_upscaler(&fsr_up_spv.bytecode)
                    .unwrap();
                renderer_pipe.set_render_scale(0.67, 0.25);
                let fsr_rgba = renderer_pipe
                    .render_frame(&RendererFrameDesc {
                        uniforms: &resized_uni,
                        instances: &frame_instances,
                        lights: &frame_lights,
                        surface_stamps: &surface_stamps,
                        ui_quad_count: 0,
                        ui_quads_bytes: &[],
                        ui_glyph_count: 0,
                        ui_glyphs_bytes: &[],
                        overlay_rgba: None,
                        present_to_swapchain: false,
                        readback_rgba: true,
                    })
                    .unwrap()
                    .unwrap();
                assert_eq!(fsr_rgba.len(), 96 * 54 * 4);
                assert!(fsr_rgba
                    .chunks_exact(4)
                    .any(|px| px[0] > 20 || px[1] > 20 || px[2] > 20));

                modern_pipe
                    .enable_fsr_upscaler(&fsr_up_spv.bytecode)
                    .unwrap();
                modern_pipe.set_render_scale(0.67, 0.25);
                let mod_fsr_rgba = modern_pipe
                    .render_frame(&RendererFrameDesc {
                        uniforms: &coherent_uni,
                        instances: &mod_inst_hiz,
                        lights: &frame_lights,
                        surface_stamps: &surface_stamps,
                        ui_quad_count: 0,
                        ui_quads_bytes: &[],
                        ui_glyph_count: 0,
                        ui_glyphs_bytes: &[],
                        overlay_rgba: None,
                        present_to_swapchain: false,
                        readback_rgba: true,
                    })
                    .unwrap()
                    .unwrap();
                assert_eq!(mod_fsr_rgba.len(), 96 * 54 * 4);
                assert!(mod_fsr_rgba
                    .chunks_exact(4)
                    .any(|px| px[0] > 20 || px[1] > 20 || px[2] > 20));
                modern_pipe.set_render_scale(1.0, 0.25);
                modern_pipe
                    .queue_ui_atlas_tile_update(0, 4, 4, &[255u8; 64])
                    .unwrap();
                modern_pipe.resize_attachments(64, 36).unwrap();
                assert_eq!(modern_pipe.extent(), (64, 36));
                assert_eq!(modern_pipe.resizes_executed(), 1);

                // Validate variable-res `BC7`/`RGBA8_SRGB` `gBindlessTextures` + 7-kernel `xray_particles_gpu.slang`!
                let bindless_tex = CompressedTextureAsset {
                    format: CompressedTextureFormat::Bc7Srgb,
                    width: 8,
                    height: 8,
                    mips: vec![
                        CompressedTextureMip {
                            width: 8,
                            height: 8,
                            bytes: vec![0xAA; 64],
                        },
                        CompressedTextureMip {
                            width: 4,
                            height: 4,
                            bytes: vec![0x55; 16],
                        },
                    ],
                };
                renderer_pipe
                    .upload_bindless_textures_batch(0, &[&bindless_tex])
                    .unwrap();

                let xray_slang = shaders_dir.join("xray_particles_gpu.slang");
                let xp_entries = [
                    "csParticleWrite",
                    "csParticlePlayer",
                    "csParticleEffectMain",
                    "csParticleEffectChild",
                    "csParticleFinish",
                    "csParticleExpandQuads",
                    "csParticleClearTailQuads",
                ];
                let xp_compiled: Vec<Vec<u8>> = xp_entries
                    .iter()
                    .map(|ep| {
                        compiler
                            .compile_file(
                                &xray_slang,
                                Some(&shaders_dir),
                                ep,
                                monorok_shader::ShaderStage::Compute,
                                monorok_shader::ShaderTarget::Spirv1_5,
                            )
                            .unwrap()
                            .bytecode
                    })
                    .collect();
                let xp_refs = [
                    xp_compiled[0].as_slice(),
                    xp_compiled[1].as_slice(),
                    xp_compiled[2].as_slice(),
                    xp_compiled[3].as_slice(),
                    xp_compiled[4].as_slice(),
                    xp_compiled[5].as_slice(),
                    xp_compiled[6].as_slice(),
                ];
                renderer_pipe.enable_xray_gpu_particles(&xp_refs).unwrap();
                assert!(renderer_pipe.has_xray_gpu_particles());

                // Validate 65K persistent `DEVICE_LOCAL` GPU compute VFX pool (`Hi-Z` / `G-Buffer`
                // scene depth collisions + `SHARC` GI bounce lighting + `16x16` tiled compositor)!
                let vfx_slang = shaders_dir.join("vfx_particles.slang");
                let vfx_clear = compiler
                    .compile_file(
                        &vfx_slang,
                        Some(&shaders_dir),
                        "csClearGpuVfxBins",
                        monorok_shader::ShaderStage::Compute,
                        monorok_shader::ShaderTarget::Spirv1_5,
                    )
                    .unwrap();
                let vfx_step = compiler
                    .compile_file(
                        &vfx_slang,
                        Some(&shaders_dir),
                        "csStepAndCollideGpuVfxPool",
                        monorok_shader::ShaderStage::Compute,
                        monorok_shader::ShaderTarget::Spirv1_5,
                    )
                    .unwrap();
                let vfx_comp = compiler
                    .compile_file(
                        &vfx_slang,
                        Some(&shaders_dir),
                        "csCompositeGpuVfxTiled",
                        monorok_shader::ShaderStage::Compute,
                        monorok_shader::ShaderTarget::Spirv1_5,
                    )
                    .unwrap();
                let _ = compiler.save_disk_cache(&shader_cache_dir, vid, did, drv);

                renderer_pipe.update_materials(&[clearcoat_gold]).unwrap();
                renderer_pipe
                    .enable_gpu_vfx_pool(
                        &vfx_clear.bytecode,
                        &vfx_step.bytecode,
                        &vfx_comp.bytecode,
                    )
                    .unwrap();
                assert!(renderer_pipe.has_gpu_vfx_pool());
                renderer_pipe.set_render_scale(1.0, 0.25);

                // Downward-firing emitter directly above `floor_mesh` (`y = 0.0`, `floorY` disabled
                // so collisions occur strictly via GPU `G-Buffer` / `Hi-Z` scene depth!)
                let mut test_em = GpuVfxEmitterCmd {
                    origin_spread: [0.0, 0.42, -0.5, 0.08],
                    dir_speed_min: [0.0, -1.0, 0.0, 4.5],
                    gravity_speed_max: [0.0, -9.8, 0.0, 5.5],
                    physics_params: [0.05, 0.2, 1.2, 0.65],
                    life_size_floor: [2.0, 0.20, 0.08, -1.0e9],
                    tint_rgba: [1.8, 0.85, 0.25, 0.95],
                    pool_range: [0, 4_096, 0, 256],
                    stretch_seed_blend: [0.04_f32.to_bits(), 0xCAFE_1234, 1, 3],
                };
                renderer_pipe.queue_gpu_vfx_emitters(&[test_em], 0.03, 4_096, true);
                let _ = renderer_pipe
                    .render_frame(&RendererFrameDesc {
                        uniforms: &resized_uni,
                        instances: &frame_instances,
                        lights: &frame_lights,
                        surface_stamps: &surface_stamps,
                        ui_quad_count: 0,
                        ui_quads_bytes: &[],
                        ui_glyph_count: 0,
                        ui_glyphs_bytes: &[],
                        overlay_rgba: None,
                        present_to_swapchain: false,
                        readback_rgba: false,
                    })
                    .unwrap();
                test_em.pool_range[3] = 0; // 0 new spawns: step existing persistent VRAM particles into `floor_mesh`!
                renderer_pipe.queue_gpu_vfx_emitters(&[test_em], 0.065, 4_096, false);
                let vfx_rgba = renderer_pipe
                    .render_frame(&RendererFrameDesc {
                        uniforms: &resized_uni,
                        instances: &frame_instances,
                        lights: &frame_lights,
                        surface_stamps: &surface_stamps,
                        ui_quad_count: 0,
                        ui_quads_bytes: &[],
                        ui_glyph_count: 0,
                        ui_glyphs_bytes: &[],
                        overlay_rgba: None,
                        present_to_swapchain: false,
                        readback_rgba: true,
                    })
                    .unwrap()
                    .unwrap();
                assert_eq!(vfx_rgba.len(), 96 * 54 * 4);
                assert_eq!(renderer_pipe.gpu_vfx_dispatches_executed(), 2);
                let vfx_cnt = renderer_pipe.readback_gpu_vfx_counters().unwrap();
                assert!(
                    vfx_cnt[0] >= 200 && vfx_cnt[1] >= 1 && vfx_cnt[2] >= 1,
                    "expected renderer persistent GPU VFX alive/G-buffer-collided/visible sprites: {vfx_cnt:?}"
                );

                modern_pipe
                    .enable_gpu_vfx_pool(
                        &vfx_clear.bytecode,
                        &vfx_step.bytecode,
                        &vfx_comp.bytecode,
                    )
                    .unwrap();
                assert!(modern_pipe.has_gpu_vfx_pool());
                let mut mod_vfx_uni = coherent_uni;
                mod_vfx_uni.counts_and_flags[0] = 64;
                mod_vfx_uni.counts_and_flags[1] = 36;
                test_em.pool_range[3] = 256;
                modern_pipe.queue_gpu_vfx_emitters(&[test_em], 0.03, 4_096, true);
                let _ = modern_pipe
                    .render_frame(&RendererFrameDesc {
                        uniforms: &mod_vfx_uni,
                        instances: &mod_inst_hiz,
                        lights: &frame_lights,
                        surface_stamps: &surface_stamps,
                        ui_quad_count: 0,
                        ui_quads_bytes: &[],
                        ui_glyph_count: 0,
                        ui_glyphs_bytes: &[],
                        overlay_rgba: None,
                        present_to_swapchain: false,
                        readback_rgba: false,
                    })
                    .unwrap();
                test_em.pool_range[3] = 0;
                modern_pipe.queue_gpu_vfx_emitters(&[test_em], 0.065, 4_096, false);
                let mod_vfx_rgba = modern_pipe
                    .render_frame(&RendererFrameDesc {
                        uniforms: &mod_vfx_uni,
                        instances: &mod_inst_hiz,
                        lights: &frame_lights,
                        surface_stamps: &surface_stamps,
                        ui_quad_count: 0,
                        ui_quads_bytes: &[],
                        ui_glyph_count: 0,
                        ui_glyphs_bytes: &[],
                        overlay_rgba: None,
                        present_to_swapchain: false,
                        readback_rgba: true,
                    })
                    .unwrap()
                    .unwrap();
                assert_eq!(mod_vfx_rgba.len(), 64 * 36 * 4);
                assert_eq!(modern_pipe.gpu_vfx_dispatches_executed(), 2);
                let mod_vfx_cnt = modern_pipe.readback_gpu_vfx_counters().unwrap();
                assert!(
                    mod_vfx_cnt[0] >= 200 && mod_vfx_cnt[1] >= 1 && mod_vfx_cnt[2] >= 1,
                    "expected Modern persistent GPU VFX alive/Hi-Z-collided/visible sprites: {mod_vfx_cnt:?}"
                );

                // Validate GPU `BC1`, `BC7` Mode 6, and `BC6H_UF16` compute compressor (`shaders/gpu_bcn_compress.slang`)!
                let bcn_path = shaders_dir.join("gpu_bcn_compress.slang");
                let bcn_bc1 = compiler
                    .compile_file(
                        &bcn_path,
                        Some(&shaders_dir),
                        "csCompressRgba8ToBc1",
                        monorok_shader::ShaderStage::Compute,
                        monorok_shader::ShaderTarget::Spirv1_5,
                    )
                    .unwrap();
                let bcn_bc7 = compiler
                    .compile_file(
                        &bcn_path,
                        Some(&shaders_dir),
                        "csCompressRgba8ToBc7Mode6",
                        monorok_shader::ShaderStage::Compute,
                        monorok_shader::ShaderTarget::Spirv1_5,
                    )
                    .unwrap();
                let bcn_bc6h = compiler
                    .compile_file(
                        &bcn_path,
                        Some(&shaders_dir),
                        "csCompressRgba16fToBc6hUf16",
                        monorok_shader::ShaderStage::Compute,
                        monorok_shader::ShaderTarget::Spirv1_5,
                    )
                    .unwrap();
                let mut src_rgba8 = vec![0u8; 8 * 8 * 4];
                for (pi, px) in src_rgba8.chunks_exact_mut(4).enumerate() {
                    px[0] = (40 + pi * 3) as u8;
                    px[1] = 180;
                    px[2] = 90;
                    px[3] = 255;
                }
                let bc1_asset = gpu
                    .compress_texture_gpu(
                        &bcn_bc1.bytecode,
                        8,
                        8,
                        &src_rgba8,
                        CompressedTextureFormat::Bc1RgbaUnorm,
                        1.0,
                    )
                    .unwrap();
                assert_eq!(bc1_asset.total_bytes(), 32);
                let bc7_asset = gpu
                    .compress_texture_gpu(
                        &bcn_bc7.bytecode,
                        8,
                        8,
                        &src_rgba8,
                        CompressedTextureFormat::Bc7Unorm,
                        1.0,
                    )
                    .unwrap();
                assert_eq!(bc7_asset.total_bytes(), 64);
                assert_eq!(bc7_asset.mips[0].bytes[0] & 0x7F, 0x40); // Mode 6 bit!

                let mut src_hdr = Vec::with_capacity(8 * 8 * 16);
                for pi in 0..64u32 {
                    for ch in [1.5_f32 + (pi as f32) * 0.1, 0.8_f32, 3.2_f32, 1.0_f32] {
                        src_hdr.extend_from_slice(&ch.to_le_bytes());
                    }
                }
                let bc6h_asset = gpu
                    .compress_texture_gpu(
                        &bcn_bc6h.bytecode,
                        8,
                        8,
                        &src_hdr,
                        CompressedTextureFormat::Bc6hUfloat,
                        1.0,
                    )
                    .unwrap();
                assert_eq!(bc6h_asset.total_bytes(), 64);
                assert_eq!(bc6h_asset.mips[0].bytes[0] & 0x1F, 0x03); // BC6H Mode 0x03!
                if gpu.supports_bc_texture_compression() {
                    renderer_pipe
                        .upload_bindless_textures_batch(1, &[&bc6h_asset])
                        .unwrap();
                }

                // Validate 4-cascade `VSM` + GPU `DBuffer` Decals + Temporal 3D Froxel Fog on `Modern`!
                let decal_spv = compiler
                    .compile_file(
                        &shaders_dir.join("gpu_decals.slang"),
                        Some(&shaders_dir),
                        "csProjectDbufferDecals",
                        monorok_shader::ShaderStage::Compute,
                        monorok_shader::ShaderTarget::Spirv1_5,
                    )
                    .unwrap()
                    .bytecode;
                let frox_path = shaders_dir.join("froxel_fog.slang");
                let frox_spvs = [
                    compiler
                        .compile_file(
                            &frox_path,
                            Some(&shaders_dir),
                            "csInjectAndTemporalFroxelFog",
                            monorok_shader::ShaderStage::Compute,
                            monorok_shader::ShaderTarget::Spirv1_5,
                        )
                        .unwrap()
                        .bytecode,
                    compiler
                        .compile_file(
                            &frox_path,
                            Some(&shaders_dir),
                            "csMarchFroxelRayTransmittance",
                            monorok_shader::ShaderStage::Compute,
                            monorok_shader::ShaderTarget::Spirv1_5,
                        )
                        .unwrap()
                        .bytecode,
                    compiler
                        .compile_file(
                            &frox_path,
                            Some(&shaders_dir),
                            "csCompositeFroxelAerialPerspective",
                            monorok_shader::ShaderStage::Compute,
                            monorok_shader::ShaderTarget::Spirv1_5,
                        )
                        .unwrap()
                        .bytecode,
                ];
                let vsm_path = shaders_dir.join("vsm_shadow.slang");
                let vsm_spvs = [
                    compiler
                        .compile_file(
                            &vsm_path,
                            Some(&shaders_dir),
                            "csResetVsmPageTable",
                            monorok_shader::ShaderStage::Compute,
                            monorok_shader::ShaderTarget::Spirv1_5,
                        )
                        .unwrap()
                        .bytecode,
                    compiler
                        .compile_file(
                            &vsm_path,
                            Some(&shaders_dir),
                            "csMarkNeededVsmPages",
                            monorok_shader::ShaderStage::Compute,
                            monorok_shader::ShaderTarget::Spirv1_5,
                        )
                        .unwrap()
                        .bytecode,
                    compiler
                        .compile_file(
                            &vsm_path,
                            Some(&shaders_dir),
                            "csClearAllocatedVsmPages",
                            monorok_shader::ShaderStage::Compute,
                            monorok_shader::ShaderTarget::Spirv1_5,
                        )
                        .unwrap()
                        .bytecode,
                    compiler
                        .compile_file(
                            &vsm_path,
                            Some(&shaders_dir),
                            "csRasterVsmShadowTris",
                            monorok_shader::ShaderStage::Compute,
                            monorok_shader::ShaderTarget::Spirv1_5,
                        )
                        .unwrap()
                        .bytecode,
                    compiler
                        .compile_file(
                            &vsm_path,
                            Some(&shaders_dir),
                            "csEvaluateVsmDirectionalMask",
                            monorok_shader::ShaderStage::Compute,
                            monorok_shader::ShaderTarget::Spirv1_5,
                        )
                        .unwrap()
                        .bytecode,
                ];
                modern_pipe
                    .enable_vsm_decal_fog_stack(Some(&decal_spv), Some(&frox_spvs), Some(&vsm_spvs))
                    .unwrap();
                modern_pipe.set_projected_decals(&[GpuDecalCmd::from_box(
                    monorok_core::Vec3::new(0.0, 0.0, -2.5),
                    monorok_core::Quat::IDENTITY,
                    monorok_core::Vec3::splat(1.2),
                    [0.95, 0.1, 0.05, 0.9],
                    0.08,
                    u32::MAX,
                    0,
                )]);
                modern_pipe.set_fog_volumes(&[GpuFogVolume::sphere(
                    monorok_core::Vec3::new(0.0, 0.5, -3.0),
                    2.5,
                    [0.7, 0.85, 1.0],
                    0.12,
                    [0.05, 0.12, 0.25],
                    0.4,
                )]);
                let dfv_rgba = modern_pipe
                    .render_frame(&RendererFrameDesc {
                        uniforms: &mod_vfx_uni,
                        instances: &mod_inst_hiz,
                        lights: &frame_lights,
                        surface_stamps: &surface_stamps,
                        ui_quad_count: 0,
                        ui_quads_bytes: &[],
                        ui_glyph_count: 0,
                        ui_glyphs_bytes: &[],
                        overlay_rgba: None,
                        present_to_swapchain: false,
                        readback_rgba: true,
                    })
                    .unwrap()
                    .unwrap();
                assert_eq!(dfv_rgba.len(), 64 * 36 * 4);

                // Validate Single-`TLAS` Unified Wave-Physics Field (`shaders/wave_field_probes.slang`)
                // on live RT Cores: enclosed stone vault vs open sunlit sky!
                if gpu.capabilities().hardware_ray_tracing {
                    let wave_path = shaders_dir.join("wave_field_probes.slang");
                    let wave_spv = compiler
                        .compile_file(
                            &wave_path,
                            Some(&shaders_dir),
                            "csEvaluateWaveFieldProbes",
                            monorok_shader::ShaderStage::Compute,
                            monorok_shader::ShaderTarget::Spirv1_5,
                        )
                        .unwrap();
                    let rt_box = GpuRtMeshAsset {
                        positions: vec![
                            [-0.5, -0.5, -0.5],
                            [0.5, -0.5, -0.5],
                            [0.5, 0.5, -0.5],
                            [-0.5, 0.5, -0.5],
                            [-0.5, -0.5, 0.5],
                            [0.5, -0.5, 0.5],
                            [0.5, 0.5, 0.5],
                            [-0.5, 0.5, 0.5],
                        ],
                        normals: vec![[0.0, 1.0, 0.0]; 8],
                        uvs: vec![[0.0, 0.0]; 8],
                        indices: vec![
                            0, 1, 2, 0, 2, 3, // -Z
                            4, 6, 5, 4, 7, 6, // +Z
                            0, 3, 7, 0, 7, 4, // -X
                            1, 5, 6, 1, 6, 2, // +X
                            3, 2, 6, 3, 6, 7, // +Y
                            0, 4, 5, 0, 5, 1, // -Y
                        ],
                    };
                    // Sealed `8m x 8m x 8m` stone vault centered at `(0, 0, 0)`, plus an outdoor probe at `(0, 20, 0)`!
                    let vault_inst = GpuRtMeshInstance::stationary(
                        0,
                        0,
                        1,
                        [
                            [8.0, 0.0, 0.0, 0.0],
                            [0.0, 8.0, 0.0, 0.0],
                            [0.0, 0.0, 8.0, 0.0],
                        ],
                    );
                    let to_sun = monorok_core::Vec3::new(0.2, 0.9, 0.2);
                    let queries = [
                        // Probe 0: Inside the sealed stone vault (`sun occluded`, `sky occluded`, long `RT60`, radar wall at `4.0 m`!)
                        monorok_rhi::GpuWaveProbeQuery::unified(
                            monorok_core::Vec3::ZERO,
                            monorok_core::Vec3::new(0.0, 0.0, -1.0),
                            10.0,
                            to_sun,
                            90_000.0,
                            15_000.0,
                            0.08,
                            0.5,
                            40.0,
                        ),
                        // Probe 1: High above vault in open sunlit sky (`sun visible`, `sky open`, anechoic `RT60`!)
                        monorok_rhi::GpuWaveProbeQuery::unified(
                            monorok_core::Vec3::new(0.0, 20.0, 0.0),
                            monorok_core::Vec3::new(0.0, 0.0, -1.0),
                            10.0,
                            to_sun,
                            90_000.0,
                            15_000.0,
                            0.08,
                            0.5,
                            40.0,
                        ),
                    ];
                    let wave_res = gpu
                        .evaluate_hardware_wave_field_probes(
                            &wave_spv.bytecode,
                            &[rt_box],
                            &[vault_inst],
                            &queries,
                        )
                        .unwrap();
                    assert_eq!(wave_res.len(), 2);
                    let inside = wave_res[0];
                    let outdoor = wave_res[1];
                    assert!(inside.photometric[1] < 0.01); // Direct sun 100% blocked inside stone vault!
                    assert!(outdoor.photometric[1] > 0.99); // Direct sun visible outdoors!
                    assert!(outdoor.total_lux() > 60_000.0);
                    assert!(inside.total_lux() < 1.0);
                    assert!(inside.estimated_rt60_sec() > outdoor.estimated_rt60_sec() * 3.0);
                    assert!((inside.radar_nearest_distance_m() - 4.0).abs() < 0.25);
                }
            }
        }
    }
}
