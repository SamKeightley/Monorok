#![forbid(unsafe_code)]
//! `monorok-rhi`: Thin, zero-overhead Safe Rust Render Hardware Interface (`GPU-001`..`GPU-009`)
//! sitting directly above DirectX 12, Vulkan 1.3, and Apple Metal 3.
//!
//! All GPU resources are referenced through strongly typed generational handles (`HND-003`) so
//! buffers, textures, and pipelines cannot be accidentally transposed at compile time.

pub mod gpu_commands;
pub mod heap;
pub mod renderer_types;
pub mod wave_probes;

pub use gpu_commands::{
    GpuDecalCmd, GpuFogVolume, GpuVfxEmitterCmd, GpuVsmCascadeDesc, GpuXrayParticleCollisionTables,
    GpuXrayParticleDispatch, GpuXrayParticlePoolClear, GpuXrayParticleQuadSpan,
    GpuXrayParticleStaticTables, GPU_VFX_POOL_CAPACITY, MAX_GPU_DECALS, MAX_GPU_FOG_VOLUMES,
    MAX_GPU_VFX_EMITTERS, VSM_CLIPMAP_CASCADES, VSM_MAX_PHYSICAL_PAGES, VSM_PAGE_GRID_DIM,
    VSM_PHYSICAL_PAGE_PX,
};
pub use heap::{GpuHeapSubAllocator, GpuSubAllocation};
pub use renderer_types::{
    pack_material_optical_flags, ArtStyleMode, DisplayTonemap, GpuAnomalyGust, GpuBindSkinVertex,
    GpuFoliageBindVertex, GpuFoliageWindJob, GpuFrameUniforms, GpuMaterial, GpuPhysicsSurfaceStamp,
    GpuPunctualLight, GpuRtMeshAsset, GpuRtMeshInstance, Visibility64Sample, WeatherMode,
};
pub use wave_probes::{
    evaluate_wave_probe_cpu, GpuWaveProbeQuery, GpuWaveProbeResult, WAVE_PROBE_MODE_ACOUSTIC_IR,
    WAVE_PROBE_MODE_ALL, WAVE_PROBE_MODE_PHOTOMETRIC, WAVE_PROBE_MODE_RADAR_CONE,
};

use std::error::Error;
use std::fmt;

use monorok_core::Handle;
pub use monorok_core::{
    CompressedTextureAsset, CompressedTextureFormat, CompressedTextureMip, GpuFrameTimings,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BufferTag;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TextureTag;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PipelineTag;

/// Strongly typed GPU buffer handle (`GPU-004`, `HND-003`).
pub type BufferHandle = Handle<BufferTag>;
/// Strongly typed GPU texture handle (`GPU-004`, `HND-003`).
pub type TextureHandle = Handle<TextureTag>;
/// Strongly typed GPU pipeline state handle (`GPU-004`, `HND-003`).
pub type PipelineHandle = Handle<PipelineTag>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BackendApi {
    DirectX12,
    Vulkan13,
    Metal3,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum HardwareQueue {
    Graphics,
    AsyncCompute,
    Transfer,
}

/// Hardware feature matrix queried at device creation so renderers select optimal paths (`GPU-008`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(clippy::struct_excessive_bools)]
pub struct DeviceCapabilities {
    pub mesh_shaders: bool,
    pub hardware_ray_tracing: bool,
    pub variable_rate_shading: bool,
    pub bindless_descriptors: bool,
    pub async_compute: bool,
    pub hdr_display: bool,
    pub timestamp_queries: bool,
}

impl DeviceCapabilities {
    /// Capabilities matching DirectX 12 Ultimate / Vulkan 1.3 + Ray Query + Mesh Shader hardware.
    pub const ULTIMATE_DESKTOP: Self = Self {
        mesh_shaders: true,
        hardware_ray_tracing: true,
        variable_rate_shading: true,
        bindless_descriptors: true,
        async_compute: true,
        hdr_display: true,
        timestamp_queries: true,
    };

    /// Baseline raster + compute hardware lacking mesh shaders and hardware ray tracing (`Q-03` Option B).
    pub const BROAD_BASELINE: Self = Self {
        mesh_shaders: false,
        hardware_ray_tracing: false,
        variable_rate_shading: false,
        bindless_descriptors: true,
        async_compute: true,
        hdr_display: false,
        timestamp_queries: true,
    };
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResourceState {
    Undefined,
    ShaderResource,
    UnorderedAccess,
    RenderTarget,
    DepthWrite,
    IndirectArgument,
    AccelerationStructureRead,
    CopySource,
    CopyDest,
    Present,
}

/// Distinguishes read-only vs mutating pass accesses for dead-pass culling (`RG-003`) and UAV hazards (`RG-002`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResourceUsage {
    Read,
    Write,
    ReadWrite,
}

impl ResourceUsage {
    #[must_use]
    pub const fn writes(self) -> bool {
        matches!(self, Self::Write | Self::ReadWrite)
    }

    #[must_use]
    pub const fn reads(self) -> bool {
        matches!(self, Self::Read | Self::ReadWrite)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResourceBarrier {
    pub texture: TextureHandle,
    pub before: ResourceState,
    pub after: ResourceState,
    pub is_uav_hazard: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BufferBarrier {
    pub buffer: BufferHandle,
    pub before: ResourceState,
    pub after: ResourceState,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MeshDispatchArgs {
    pub group_count_x: u32,
    pub group_count_y: u32,
    pub group_count_z: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TextureDesc {
    pub label: &'static str,
    pub width: u32,
    pub height: u32,
    pub mips: u16,
}

impl TextureDesc {
    /// Approximate uncompressed RGBA16F footprint in bytes used by transient memory aliasing (`RG-005`).
    #[must_use]
    pub fn estimated_bytes(&self) -> u64 {
        let base = u64::from(self.width) * u64::from(self.height) * 8;
        if self.mips > 1 {
            (base * 4) / 3
        } else {
            base
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BufferDesc {
    pub label: &'static str,
    pub size_bytes: u64,
    pub cpu_visible: bool,
}

/// Platform window surface descriptor passed to RHI swapchain creation (`PLAT-001`, `GPU-001`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SurfaceDesc {
    pub hinstance: usize,
    pub hwnd: usize,
    pub width: u32,
    pub height: u32,
    pub vsync: bool,
    pub hdr_scrgb: bool,
}

/// Recorded GPU pass breadcrumb used for structured `RhiError::DeviceLost` crash reports (`RES-001`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BreadcrumbEntry {
    pub timeline_value: u64,
    pub pass_label: &'static str,
    pub queue: HardwareQueue,
}

/// Bounded ring of recent GPU pass breadcrumbs for `RES-001` device-lost diagnostics.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DeviceBreadcrumbLog {
    entries: Vec<BreadcrumbEntry>,
    max_entries: usize,
}

impl DeviceBreadcrumbLog {
    #[must_use]
    pub fn with_capacity(max_entries: usize) -> Self {
        let cap = max_entries.max(8);
        Self {
            entries: Vec::with_capacity(cap),
            max_entries: cap,
        }
    }

    pub fn record(&mut self, timeline_value: u64, pass_label: &'static str, queue: HardwareQueue) {
        if self.max_entries == 0 {
            self.max_entries = 32;
        }
        if self.entries.len() >= self.max_entries {
            self.entries.remove(0);
        }
        self.entries.push(BreadcrumbEntry {
            timeline_value,
            pass_label,
            queue,
        });
    }

    #[must_use]
    pub fn entries(&self) -> &[BreadcrumbEntry] {
        &self.entries
    }

    /// Formats a human-readable structured GPU crash report (`RES-001`, `GEN-010`).
    #[must_use]
    pub fn format_crash_report(&self, adapter_name: &str, error: RhiError) -> String {
        use std::fmt::Write as _;
        let mut out = String::new();
        let _ = writeln!(
            out,
            "=== Monorok GPU Device Diagnostic Report (RES-001) ==="
        );
        let _ = writeln!(out, "Adapter : {adapter_name}");
        let _ = writeln!(out, "Reason  : {error}");
        let _ = writeln!(out, "Recent Pass Breadcrumbs ({}):", self.entries.len());
        for entry in &self.entries {
            let _ = writeln!(
                out,
                "  [fence={}] {:?} :: {}",
                entry.timeline_value, entry.queue, entry.pass_label
            );
        }
        out
    }
}

/// Actionable GPU layer error (`GEN-010`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RhiError {
    OutOfDeviceMemory,
    BackendInitFailed,
    InvalidDescriptorSlot,
    DeviceLost,
}

impl fmt::Display for RhiError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::OutOfDeviceMemory => write!(
                f,
                "GPU device memory exhausted while allocating resource; lower texture pool or shadow resolution"
            ),
            Self::BackendInitFailed => write!(
                f,
                "failed to initialize graphics backend; verify GPU driver supports DirectX 12 or Vulkan 1.3"
            ),
            Self::InvalidDescriptorSlot => write!(
                f,
                "invalid texture/buffer descriptor dimensions (width and height must be non-zero)"
            ),
            Self::DeviceLost => write!(
                f,
                "GPU device was removed or reset by the OS driver; inspect breadcrumb diagnostics"
            ),
        }
    }
}

impl Error for RhiError {}

/// Safe command encoder trait implemented by each platform HAL crate (`GPU-001`, `GPU-009`).
pub trait CommandEncoder {
    fn begin_pass(&mut self, label: &'static str, queue: HardwareQueue);
    fn transition_barriers(&mut self, barriers: &[ResourceBarrier]);
    fn transition_buffer_barriers(&mut self, _barriers: &[BufferBarrier]) {}
    fn bind_pipeline(&mut self, pipeline: PipelineHandle);
    fn dispatch_meshlets(&mut self, args: MeshDispatchArgs);
    fn dispatch_compute(&mut self, groups_x: u32, groups_y: u32, groups_z: u32);
    fn dispatch_rays(&mut self, width: u32, height: u32);
    fn end_pass(&mut self);
}

/// Safe GPU device abstraction implemented by `monorok-rhi-dx12`, `monorok-rhi-vk`, and `monorok-rhi-metal`.
pub trait GraphicsDevice: Send + Sync {
    type Encoder: CommandEncoder;

    fn api(&self) -> BackendApi;
    fn adapter_name(&self) -> &str;
    fn capabilities(&self) -> DeviceCapabilities;
    /// Allocates a device texture and registers its bindless descriptor (`GPU-003`, `GPU-004`).
    ///
    /// # Errors
    /// Returns [`RhiError`] if dimensions are zero or device memory is exhausted.
    fn create_texture(&mut self, desc: &TextureDesc) -> Result<TextureHandle, RhiError>;
    /// Allocates a GPU buffer (`GPU-004`).
    ///
    /// # Errors
    /// Returns [`RhiError`] if `size_bytes == 0` or device memory is exhausted.
    fn create_buffer(&mut self, desc: &BufferDesc) -> Result<BufferHandle, RhiError>;
    fn begin_frame(&mut self) -> Self::Encoder;
    /// Submits recorded work and signals the frame timeline fence (`GPU-001`).
    ///
    /// # Errors
    /// Returns [`RhiError::DeviceLost`] if submission fails due to a driver reset.
    fn submit_and_present(&mut self, encoder: Self::Encoder) -> Result<u64, RhiError>;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpu_heap_sub_allocator_aligns_coalesces_and_tracks_vram_pressure() {
        let mut heap = GpuHeapSubAllocator::new(1024 * 1024, 512 * 1024);
        let a = heap.allocate(10_000).unwrap();
        let b = heap.allocate(70_000).unwrap();
        assert_eq!(a.offset_bytes, 0);
        assert_eq!(a.aligned_size_bytes, 64 * 1024);
        assert_eq!(b.offset_bytes, 64 * 1024);
        assert_eq!(b.aligned_size_bytes, 128 * 1024);
        assert!(!heap.is_over_vram_budget());

        heap.notify_os_vram_budget(128 * 1024);
        assert!(heap.is_over_vram_budget());

        heap.free(a);
        heap.free(b);
        assert_eq!(heap.used_bytes(), 0);
        assert_eq!(heap.high_water_bytes(), 192 * 1024);

        // Coalesced free list allows allocating the full 1 MiB capacity in one block.
        let full = heap.allocate(1024 * 1024).unwrap();
        assert_eq!(full.offset_bytes, 0);
    }
}
