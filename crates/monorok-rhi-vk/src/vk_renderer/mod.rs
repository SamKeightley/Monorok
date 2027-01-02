//! Complete Monorok v6.0 Hardened Zero-Allocation renderer Vulkan 1.3 GPU Pipeline (`VulkanRenderer`):
//! - **Zero-Alloc `FRAMES_IN_FLIGHT = 2` Ring**: Dedicated per-slot `VkCommandPool`, `VkCommandBuffer`,
//!   `VkDescriptorSet`s, reusable `TLAS` + `BLAS` scratch, and persistently mapped upload buffers
//!   (`0` `vkAllocateMemory`/`vkCreateBuffer`/`vkCreateDescriptorPool`/`vkDeviceWaitIdle` calls per frame!).
//! - **Pure `DEVICE_LOCAL` GDDR7 VRAM Buffers**: G-buffer, `65,536`-slot Cascaded Jittered `SHARC` GI cache,
//!   `16,384`-cell Atomic Caustic Photon Hash Grid, Spatiotemporal `ReSTIR GI` reservoirs, double-buffered
//!   `ReBLUR`/SVGF history, 256-bin luminance histogram, `16×16` UI tile bins, and final RGBA target.
//! - **Mipmapped (`5`-mip) `256×256` Trilinear PBR/Sprite Atlas** + `VK_GEOMETRY_OPAQUE_BIT_KHR` hardware RT fast-path.
//! - **Single-Submission 6-Kernel Compute Chain + Zero-Copy `VkSwapchainKHR` Blit** (`GPU-001`..`GPU-011`, `REN-H02`..`REN-H06`).

mod aaa_passes;
mod frame_passes;
mod init;
mod lifecycle;
mod resources;
mod types;
mod xray_vfx;

use std::collections::BTreeMap;

use std::sync::{Arc, Mutex};

use monorok_rhi::{
    GpuFrameTimings, GpuFrameUniforms, GpuMaterial, GpuPhysicsSurfaceStamp, GpuPunctualLight,
    GpuXrayParticleDispatch, RhiError,
};

use crate::vk_common::{CachedComputePso, PersistentBlasEntry};
use crate::vk_gpu_vfx::VulkanGpuVfxPool;
use crate::vk_hal::imp::{
    VkBuffer, VkDescriptorSetLayout, VkDeviceMemory, VkImage, VkImageView, VkSampler,
    VulkanHardwareRuntime,
};
use crate::vk_rt::VkAsInstanceKHR;
use crate::{GpuRtMeshAsset, GpuRtMeshInstance};

use aaa_passes::{DualKawaseBloomState, FoliageWindGpuState, RtFroxelFogState};
pub(crate) use types::{resolve_slot_gpu_timings, PASS_TIMESTAMP_COUNT};
use types::{
    FrameInFlightSlot, PersistentUploadBuf, QueuedGpuSkinJob, QueuedMeshStream, QueuedTileUpdate,
    RendererInstance, XrayGpuParticleSimState,
};

pub const FRAMES_IN_FLIGHT: usize = 2;
pub const HIRES_3D_TILE_OFFSET: u32 = 32_768;
pub const HIRES_3D_INTERACTIVE_LAYERS: u32 = 224;
pub const BINDLESS_3D_TILE_OFFSET: u32 = 65_536;
pub const MAX_BINDLESS_3D_TEXTURES: u32 = 2_048;

/// Creation parameters for [`VulkanRenderer`].
#[derive(Clone, Copy, Debug)]
pub struct RendererInitDesc<'a> {
    pub photon_spirv: &'a [u8],
    pub photon_entry: &'a str,
    pub rt_spirv: &'a [u8],
    pub rt_entry: &'a str,
    pub hist_build_spirv: &'a [u8],
    pub hist_build_entry: &'a str,
    pub hist_resolve_spirv: &'a [u8],
    pub hist_resolve_entry: &'a str,
    pub atrous_spirv: Option<&'a [u8]>,
    pub atrous_entry: &'a str,
    pub post_spirv: &'a [u8],
    pub post_entry: &'a str,
    pub ui_bin_spirv: &'a [u8],
    pub ui_bin_entry: &'a str,
    pub ui_spirv: &'a [u8],
    pub ui_entry: &'a str,
    pub width: u32,
    pub height: u32,
    pub meshes: &'a [GpuRtMeshAsset],
    pub deformable_flags: &'a [bool],
    pub opaque_flags: &'a [bool],
    pub materials: &'a [GpuMaterial],
    pub pbr_atlas_w: u32,
    pub pbr_atlas_h: u32,
    pub pbr_atlas_tile_px: u32,
    pub pbr_atlas_rgba8: &'a [u8],
    pub msdf_atlas_w: u32,
    pub msdf_atlas_h: u32,
    pub msdf_atlas_rgba8: &'a [u8],
}

/// Dynamic `RGBA8` HUD / Split-Screen overlay composited directly on GPU in Pass 3.
#[derive(Clone, Copy, Debug)]
pub struct RendererOverlayDesc<'a> {
    pub width: u32,
    pub height: u32,
    /// Target viewport rectangle `[x, y, width, height]` in swapchain/render pixels.
    pub dst_rect: [u32; 4],
    /// When `true`, pixels outside `dst_rect` are cleared to solid black (`4:3 CRT` pillarbox/letterbox).
    pub letterbox_bars: bool,
    pub rgba8: &'a [u8],
}

/// Per-frame render + physics stamps + UI/sprite composite + zero-copy presentation inputs.
#[derive(Clone, Copy, Debug)]
pub struct RendererFrameDesc<'a> {
    pub uniforms: &'a GpuFrameUniforms,
    pub instances: &'a [GpuRtMeshInstance],
    pub lights: &'a [GpuPunctualLight],
    pub surface_stamps: &'a [GpuPhysicsSurfaceStamp],
    pub ui_quad_count: u32,
    pub ui_quads_bytes: &'a [u8],
    pub ui_glyph_count: u32,
    pub ui_glyphs_bytes: &'a [u8],
    pub overlay_rgba: Option<RendererOverlayDesc<'a>>,
    pub present_to_swapchain: bool,
    pub readback_rgba: bool,
}

/// Complete hardened GPU-resident renderer ray-tracing, photon caustics, `ReSTIR GI`, cascaded `SHARC`,
/// `ReBLUR`, tiled UI/Sprite/MSDF, and zero-copy swapchain presentation pipeline (`GPU-001`..`GPU-011`).
pub struct VulkanRenderer {
    hw: Arc<Mutex<VulkanHardwareRuntime>>,
    width: u32,
    height: u32,
    atlas_w: u32,
    atlas_h: u32,
    atlas_tile_px: u32,
    atlas_mip_levels: u32,
    ui_atlas_w: u32,
    ui_atlas_h: u32,
    ui_atlas_tile_px: u32,
    hires_array_side: u32,
    hires_array_layers: u32,
    hires_array_mips: u32,
    hires_array_img: VkImage,
    hires_array_mem: VkDeviceMemory,
    hires_array_view: VkImageView,
    sky_strip_w: u32,
    sky_strip_h: u32,
    sky_strips: [(VkImage, VkDeviceMemory, VkImageView, VkSampler); 2],
    sky_strips_ready: [bool; 2],
    sky_clouds_side: u32,
    sky_clouds_img: VkImage,
    sky_clouds_mem: VkDeviceMemory,
    sky_clouds_view: VkImageView,
    sky_clouds_sampler: VkSampler,
    sky_clouds_ready: bool,
    blas_entries: Vec<PersistentBlasEntry>,
    blas_opaque_flags: Vec<bool>,
    mat_is_particle: Vec<bool>,
    mat_is_caustic: Vec<bool>,
    blas_deform_offsets: Vec<(usize, usize)>,
    deform_scratch_buf: VkBuffer,
    deform_scratch_mem: VkDeviceMemory,
    deform_scratch_addr: u64,
    deform_scratch_cap: u64,
    deform_gpu_pos_buf: VkBuffer,
    deform_gpu_pos_mem: VkDeviceMemory,
    deform_gpu_pos_cap: u64,
    skin_dsl: VkDescriptorSetLayout,
    skin_pso: Option<CachedComputePso>,
    fsr_dsl: VkDescriptorSetLayout,
    fsr_pso: Option<CachedComputePso>,
    xray_sim_dsl: VkDescriptorSetLayout,
    xray_exp_dsl: VkDescriptorSetLayout,
    xray_sim: Option<XrayGpuParticleSimState>,
    gpu_vfx_pool: Option<VulkanGpuVfxPool>,
    queued_xray_dispatches: Vec<GpuXrayParticleDispatch>,
    latest_xray_status: Option<(u64, Vec<u32>)>,
    bindless_textures: Vec<Option<(VkImage, crate::vk_hal::imp::VkPooledAlloc, VkImageView)>>,
    retired_bindless_images: Vec<(u64, VkImage, crate::vk_hal::imp::VkPooledAlloc, VkImageView)>,
    render_scale: f32,
    prev_applied_scale: f32,
    fsr_sharpness: f32,
    skin_bind_upload: Option<PersistentUploadBuf>,
    skin_bind_cursor: u32,
    mesh_skin_ranges: BTreeMap<usize, (u32, u32)>,
    queued_gpu_skin_jobs: Vec<QueuedGpuSkinJob>,
    queued_mesh_streams: Vec<QueuedMeshStream>,
    pending_deform_pos_bytes: Vec<u8>,
    pending_deform_ssbo_bytes: Vec<u8>,
    pending_blas_refits: Vec<(usize, bool)>,
    vk_instances_scratch: Vec<VkAsInstanceKHR>,
    instance_metas_scratch: Vec<RendererInstance>,
    total_packed_verts: u32,
    total_packed_tris: u32,
    verts_buf: VkBuffer,
    verts_mem: VkDeviceMemory,
    verts_size: u64,
    tris_buf: VkBuffer,
    tris_mem: VkDeviceMemory,
    tris_size: u64,
    mats_cap_bytes: usize,
    cached_materials: Vec<GpuMaterial>,
    materials_generation: u64,
    radiance_cache_buf: VkBuffer,
    radiance_cache_mem: VkDeviceMemory,
    radiance_cache_size: u64,
    caustic_photon_buf: VkBuffer,
    caustic_photon_mem: VkDeviceMemory,
    caustic_photon_size: u64,
    clustered_light_buf: VkBuffer,
    clustered_light_mem: VkDeviceMemory,
    cluster_light_pso: Option<CachedComputePso>,
    sky_lut_buf: VkBuffer,
    sky_lut_mem: VkDeviceMemory,
    sky_lut_pso: Option<CachedComputePso>,
    dummy_post_f4_buf: VkBuffer,
    dummy_post_f4_mem: VkDeviceMemory,
    temporal_reproject_pso: Option<CachedComputePso>,
    rt_froxel_fog: Option<RtFroxelFogState>,
    dual_kawase_bloom: Option<DualKawaseBloomState>,
    foliage_wind: Option<FoliageWindGpuState>,
    rain_wetness_override: f32,
    puddle_coverage_override: f32,
    desc_epoch: u64,
    reservoir_bufs: [(VkBuffer, VkDeviceMemory); 2],
    reservoir_size: u64,
    exposure_buf: VkBuffer,
    exposure_mem: VkDeviceMemory,
    histogram_buf: VkBuffer,
    histogram_mem: VkDeviceMemory,
    gbuffer_buf: VkBuffer,
    gbuffer_mem: VkDeviceMemory,
    gbuffer_size: u64,
    history_bufs: [(VkBuffer, VkDeviceMemory); 2],
    history_size: u64,
    history_parity: usize,
    atrous_buf: VkBuffer,
    atrous_mem: VkDeviceMemory,
    atrous_size: u64,
    ui_tile_bins_buf: VkBuffer,
    ui_tile_bins_mem: VkDeviceMemory,
    ui_tile_bins_size: u64,
    final_rgba_buf: VkBuffer,
    final_rgba_mem: VkDeviceMemory,
    final_rgba_size: u64,
    scaled_rgba_buf: VkBuffer,
    scaled_rgba_mem: VkDeviceMemory,
    present_blit_img: VkImage,
    present_blit_mem: VkDeviceMemory,
    readback_stage_buf: VkBuffer,
    readback_stage_mem: VkDeviceMemory,
    pbr_atlas_img: VkImage,
    pbr_atlas_mem: VkDeviceMemory,
    pbr_atlas_view: VkImageView,
    pbr_atlas_sampler: VkSampler,
    ui_atlas_img: VkImage,
    ui_atlas_mem: VkDeviceMemory,
    ui_atlas_view: VkImageView,
    ui_atlas_sampler: VkSampler,
    msdf_atlas_img: VkImage,
    msdf_atlas_mem: VkDeviceMemory,
    msdf_atlas_view: VkImageView,
    msdf_atlas_sampler: VkSampler,
    photon_pso: CachedComputePso,
    rt_pso: CachedComputePso,
    hist_build_pso: CachedComputePso,
    hist_resolve_pso: CachedComputePso,
    atrous_pso: Option<CachedComputePso>,
    post_pso: CachedComputePso,
    ui_bin_pso: CachedComputePso,
    ui_pso: CachedComputePso,
    ring_slots: Vec<FrameInFlightSlot>,
    queued_tile_updates: Vec<QueuedTileUpdate>,
    queued_ui_tile_updates: Vec<QueuedTileUpdate>,
    queued_hires_updates: Vec<QueuedTileUpdate>,
    ring_cursor: usize,
    last_submitted_timeline: u64,
    frames_rendered: u64,
    blas_refits_executed: u64,
    mesh_streams_executed: u64,
    resizes_executed: u64,
    zero_copy_presents: u64,
    last_gpu_timings: GpuFrameTimings,
}

impl std::fmt::Debug for VulkanRenderer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VulkanRenderer")
            .field("width", &self.width)
            .field("height", &self.height)
            .field("atlas_tile_px", &self.atlas_tile_px)
            .field("atlas_mip_levels", &self.atlas_mip_levels)
            .field("in_flight_ring_size", &self.ring_slots.len())
            .field("persistent_blas_count", &self.blas_entries.len())
            .field("frames_rendered", &self.frames_rendered)
            .field("blas_refits_executed", &self.blas_refits_executed)
            .field("zero_copy_presents", &self.zero_copy_presents)
            .finish_non_exhaustive()
    }
}

impl VulkanRenderer {
    #[must_use]
    pub const fn last_gpu_timings(&self) -> GpuFrameTimings {
        self.last_gpu_timings
    }

    #[must_use]
    pub const fn extent(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    #[must_use]
    pub const fn resizes_executed(&self) -> u64 {
        self.resizes_executed
    }

    /// Executes the complete Monorok v6.0 frame (`In-Command-Buffer TLAS Build` -> `Pass 0 Photon Caustics` ->
    /// `Pass 1 8×8 RT/ReSTIR/SHARC/Spectral/Thin-Film` -> `Pass 1.5 256-Bin Histogram Auto-Exposure` ->
    /// `Pass 2 12×12 LDS SVGF/ReBLUR/Art-Modes` -> `Pass 3 16×16 Tiled UI/Sprites/MSDF` ->
    /// `Zero-Copy VkSwapchainKHR Blit`) using the pre-allocated 2-frame-in-flight ring with ZERO
    /// per-frame Vulkan allocations (`GPU-001`..`GPU-011`).
    ///
    /// # Errors
    /// Returns [`RhiError`] on invalid instance/dimension inputs or GPU device loss.
    pub fn render_frame(
        &mut self,
        frame: &RendererFrameDesc<'_>,
    ) -> Result<Option<Vec<u8>>, RhiError> {
        let scene_flags = self.validate_and_pack_frame_instances(frame)?;
        let slot_idx = self.ring_cursor;
        self.ring_cursor = (self.ring_cursor + 1) % self.ring_slots.len();

        let hw_arc = Arc::clone(&self.hw);
        let mut guard = hw_arc.lock().map_err(|_| RhiError::BackendInitFailed)?;
        let rt = guard.load_rt_fns().ok_or(RhiError::BackendInitFailed)?;

        let mut prep =
            self.sync_frame_slot_and_scene_uploads(&mut guard, slot_idx, frame, scene_flags)?;
        self.record_acceleration_and_skinning_passes(&guard, &rt, &mut prep);
        self.record_primary_rt_and_restir_passes(&guard, &prep);
        self.record_denoiser_post_and_ui_passes(&guard, &prep);
        let (maybe_rgba, did_zero_copy_present) =
            self.submit_and_present_swapchain(&mut guard, &prep, frame.readback_rgba)?;
        drop(guard);

        if !prep.pure_2d_only {
            self.pending_blas_refits.clear();
        }
        self.history_parity ^= 1;
        self.frames_rendered += 1;
        if did_zero_copy_present {
            self.zero_copy_presents += 1;
        }
        Ok(maybe_rgba)
    }
}
