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
mod tests;
