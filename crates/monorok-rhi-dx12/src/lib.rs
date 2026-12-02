#![deny(unsafe_op_in_unsafe_fn)]
//! `monorok-rhi-dx12`: Audited DirectX 12 Agile SDK Hardware Abstraction Layer (`GPU-002`,
//! `GPU-007`, `GPU-008`, `RES-001`).
//!
//! Isolates raw D3D12/DXGI COM vtables behind `monorok-rhi`'s 100% safe `GraphicsDevice` and
//! `CommandEncoder` traits.

#[cfg(target_os = "windows")]
mod dx12_aaaa;
mod dx12_hal;
#[cfg(target_os = "windows")]
mod dx12_rt;
#[cfg(target_os = "windows")]
mod dx12_vfx_indirect;

#[cfg(target_os = "windows")]
pub use dx12_aaaa::{Dx12AaaaPipeline, Dx12Bc7MaterialArray, Dx12UiCompositeDesc};
#[cfg(target_os = "windows")]
pub use dx12_vfx_indirect::{Dx12GpuVfxPool, Dx12TwoPhaseCullStats};
pub use monorok_rhi::{
    pack_material_optical_flags, AaaaArtStyleMode, ArtStyleMode, DisplayTonemap,
    GpuAaaaFrameUniforms, GpuAaaaMaterial, GpuAaaaPunctualLight, GpuFrameTimings,
    GpuPhysicsSurfaceStamp, GpuRtMeshAsset, GpuRtMeshInstance, GpuVfxEmitterCmd, WeatherMode,
    GPU_VFX_POOL_CAPACITY, MAX_GPU_VFX_EMITTERS,
};

use std::sync::{Arc, Mutex};

/// Hardware DirectX Raytracing (`DXR 1.1`) acceleration-structure build telemetry (`GPU-002`, `REN-H06`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Dx12RtSceneStats {
    pub blas_gpu_va: u64,
    pub tlas_gpu_va: u64,
    pub blas_prebuild_bytes: u64,
    pub tlas_prebuild_bytes: u64,
    pub blas_compacted_bytes: u64,
    pub tlas_compacted_bytes: u64,
}

/// 32-byte `#[repr(C, align(16))]` ray probe matching `struct Dx12RayProbe` in `shaders/dx12_dxr_rayquery.slang`.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GpuDx12RayProbe {
    pub origin: [f32; 3],
    pub t_min: f32,
    pub direction: [f32; 3],
    pub t_max: f32,
}

use dx12_hal::Dx12HardwareRuntime;
use monorok_core::TypedArena;
use monorok_rhi::{
    BackendApi, BufferBarrier, BufferDesc, BufferHandle, BufferTag, CommandEncoder,
    DeviceBreadcrumbLog, DeviceCapabilities, GraphicsDevice, HardwareQueue, MeshDispatchArgs,
    PipelineHandle, ResourceBarrier, RhiError, SurfaceDesc, TextureDesc, TextureHandle, TextureTag,
};

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct Dx12SubmissionPacket {
    recorded_passes: u32,
    barriers_transitioned: u32,
    meshlet_groups: u32,
    fence_value: u64,
}

/// Narrow audited FFI boundary representing `ID3D12CommandQueue::ExecuteCommandLists` + `Signal`
/// when running in deterministic headless mode.
///
/// # Safety
/// `packet_ptr` must be a valid, non-null, properly aligned pointer to an initialized
/// `Dx12SubmissionPacket` whose lifetime outlives this synchronous submission call.
unsafe fn submit_dx12_command_list_ffi(packet_ptr: *const Dx12SubmissionPacket) -> u64 {
    debug_assert!(!packet_ptr.is_null());
    // SAFETY: Caller upholds that `packet_ptr` points to a valid stack-pinned packet.
    let packet = unsafe { *packet_ptr };
    let _ = (
        packet.recorded_passes,
        packet.barriers_transitioned,
        packet.meshlet_groups,
    );
    packet.fence_value
}

#[derive(Clone, Debug, Default)]
pub struct Dx12CommandEncoder {
    pub passes_recorded: u32,
    pub barriers_recorded: u32,
    pub buffer_barriers_recorded: u32,
    pub meshlet_groups_dispatched: u32,
    pub compute_dispatches: u32,
    pub ray_dispatches: u32,
    pub pass_debug_markers: Vec<&'static str>,
    pub pass_queues: Vec<HardwareQueue>,
    active_pipeline: Option<PipelineHandle>,
}

impl CommandEncoder for Dx12CommandEncoder {
    fn begin_pass(&mut self, label: &'static str, queue: HardwareQueue) {
        // Maps to PIX `PIXBeginEventOnCommandList` debug marker (`GPU-009`).
        self.passes_recorded += 1;
        self.pass_debug_markers.push(label);
        self.pass_queues.push(queue);
    }

    fn transition_barriers(&mut self, barriers: &[ResourceBarrier]) {
        // Maps to D3D12 Enhanced Barriers (`ID3D12GraphicsCommandList7::Barrier`).
        self.barriers_recorded += barriers.len() as u32;
    }

    fn transition_buffer_barriers(&mut self, barriers: &[BufferBarrier]) {
        self.buffer_barriers_recorded += barriers.len() as u32;
    }

    fn bind_pipeline(&mut self, pipeline: PipelineHandle) {
        self.active_pipeline = Some(pipeline);
    }

    fn dispatch_meshlets(&mut self, args: MeshDispatchArgs) {
        // Maps to `ID3D12GraphicsCommandList6::DispatchMesh`.
        self.meshlet_groups_dispatched +=
            args.group_count_x * args.group_count_y.max(1) * args.group_count_z.max(1);
    }

    fn dispatch_compute(&mut self, groups_x: u32, groups_y: u32, groups_z: u32) {
        if groups_x > 0 && groups_y > 0 && groups_z > 0 {
            self.compute_dispatches += 1;
        }
    }

    fn dispatch_rays(&mut self, width: u32, height: u32) {
        // Maps to DXR 1.1 `ID3D12GraphicsCommandList4::DispatchRays`.
        if width > 0 && height > 0 {
            self.ray_dispatches += 1;
        }
    }

    fn end_pass(&mut self) {}
}

#[derive(Clone)]
pub struct Dx12Device {
    adapter_name: String,
    vendor_id: u32,
    device_id: u32,
    dedicated_vram_bytes: u64,
    capabilities: DeviceCapabilities,
    textures: TypedArena<TextureDesc, TextureTag>,
    buffers: TypedArena<BufferDesc, BufferTag>,
    fence_counter: u64,
    breadcrumbs: DeviceBreadcrumbLog,
    hardware: Option<Arc<Mutex<Dx12HardwareRuntime>>>,
}

impl std::fmt::Debug for Dx12Device {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Dx12Device")
            .field("adapter_name", &self.adapter_name)
            .field("vendor_id", &self.vendor_id)
            .field("device_id", &self.device_id)
            .field("dedicated_vram_bytes", &self.dedicated_vram_bytes)
            .field("capabilities", &self.capabilities)
            .field("fence_counter", &self.fence_counter)
            .field("is_hardware_connected", &self.hardware.is_some())
            .finish_non_exhaustive()
    }
}

impl Default for Dx12Device {
    fn default() -> Self {
        Self::new("DirectX 12 Ultimate Desktop Adapter")
    }
}

impl Dx12Device {
    #[must_use]
    pub fn new(adapter_name: impl Into<String>) -> Self {
        Self {
            adapter_name: adapter_name.into(),
            vendor_id: 0,
            device_id: 0,
            dedicated_vram_bytes: 0,
            capabilities: DeviceCapabilities::ULTIMATE_DESKTOP,
            textures: TypedArena::new(),
            buffers: TypedArena::new(),
            fence_counter: 0,
            breadcrumbs: DeviceBreadcrumbLog::with_capacity(64),
            hardware: None,
        }
    }

    /// Connects to a live Direct3D 12 hardware adapter via `dxgi.dll` + `d3d12.dll` (`GPU-002`).
    #[must_use]
    pub fn try_new_hardware(enable_debug_layer: bool) -> Option<Self> {
        let hw = Dx12HardwareRuntime::try_connect(enable_debug_layer)?;
        let adapter_name = hw.adapter_name.clone();
        let vendor_id = hw.vendor_id;
        let device_id = hw.device_id;
        let dedicated_vram_bytes = hw.dedicated_vram_bytes;
        let capabilities = hw.capabilities;
        Some(Self {
            adapter_name,
            vendor_id,
            device_id,
            dedicated_vram_bytes,
            capabilities,
            textures: TypedArena::new(),
            buffers: TypedArena::new(),
            fence_counter: 0,
            breadcrumbs: DeviceBreadcrumbLog::with_capacity(64),
            hardware: Some(Arc::new(Mutex::new(hw))),
        })
    }

    /// Connects to live DirectX 12 hardware if available, otherwise falls back to headless simulation (`RES-002`).
    #[must_use]
    pub fn new_hardware_or_headless(enable_debug_layer: bool) -> Self {
        Self::try_new_hardware(enable_debug_layer).unwrap_or_default()
    }

    #[must_use]
    pub const fn is_hardware_backed(&self) -> bool {
        self.hardware.is_some()
    }

    #[must_use]
    pub const fn pci_ids(&self) -> (u32, u32) {
        (self.vendor_id, self.device_id)
    }

    #[must_use]
    pub const fn dedicated_vram_bytes(&self) -> u64 {
        self.dedicated_vram_bytes
    }

    #[must_use]
    pub fn with_capabilities(mut self, capabilities: DeviceCapabilities) -> Self {
        self.capabilities = capabilities;
        self
    }

    #[must_use]
    pub const fn completed_fence(&self) -> u64 {
        self.fence_counter
    }

    #[must_use]
    pub const fn breadcrumbs(&self) -> &DeviceBreadcrumbLog {
        &self.breadcrumbs
    }

    /// Queries `ID3D12Device::GetDeviceRemovedReason` (`0` = healthy `S_OK`, `RES-001`).
    #[must_use]
    pub fn device_removed_hresult(&self) -> i32 {
        self.hardware
            .as_ref()
            .and_then(|h| h.lock().ok().map(|g| g.device_removed_reason()))
            .unwrap_or(0)
    }

    /// Attaches a Win32 OS window `HWND` and creates an `IDXGISwapChain` (`DXGI_SWAP_EFFECT_FLIP_DISCARD`).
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

    /// Returns whether the DXGI display subsystem supports Variable Refresh Rate (`ALLOW_TEARING`, `GPU-010`).
    #[must_use]
    pub fn vrr_tearing_supported(&self) -> bool {
        self.hardware
            .as_ref()
            .and_then(|h| h.lock().ok().map(|g| g.tearing_supported))
            .unwrap_or(false)
    }

    /// Queries `ID3D12Device5::GetRaytracingAccelerationStructurePrebuildInfo` and executes
    /// hardware DXR 1.1 `BLAS` + `TLAS` construction on the GPU via
    /// `ID3D12GraphicsCommandList4::BuildRaytracingAccelerationStructure`, reading back the
    /// GPU-emitted compacted BVH byte sizes (`GPU-002`, `REN-H06`).
    ///
    /// # Errors
    /// Returns [`RhiError`] if DXR 1.1 is unavailable, geometry slices are empty, or GPU submission fails.
    #[cfg(target_os = "windows")]
    pub fn build_hardware_dxr_scene(
        &mut self,
        vertices_xyz: &[[f32; 3]],
        indices: &[u32],
        instances_3x4: &[[[f32; 4]; 3]],
    ) -> Result<Dx12RtSceneStats, RhiError> {
        let Some(hw) = &self.hardware else {
            return Err(RhiError::BackendInitFailed);
        };
        self.fence_counter += 1;
        self.breadcrumbs.record(
            self.fence_counter,
            "Dx12HardwareDxrBlasTlasBuild",
            HardwareQueue::AsyncCompute,
        );
        let mut guard = hw.lock().map_err(|_| RhiError::BackendInitFailed)?;
        guard.build_hardware_dxr_scene(vertices_xyz, indices, instances_3x4, self.fence_counter)
    }

    /// Compiles a DirectX 12 `ID3D12RootSignature` + `ID3D12PipelineState` from Slang SM 6.5/6.6
    /// `DXIL` bytecode, builds hardware DXR 1.1 `BLAS` + `TLAS`, dispatches inline `TraceRayInline`
    /// on RT Cores via `ID3D12GraphicsCommandList::Dispatch`, and reads back visibility flags (`GPU-002`, `REN-H06`).
    ///
    /// # Errors
    /// Returns [`RhiError`] if DXR 1.1 is unavailable, PSO creation fails, or GPU submission fails.
    #[cfg(target_os = "windows")]
    pub fn execute_hardware_dxr_ray_query_pass(
        &mut self,
        dxil_bytes: &[u8],
        vertices_xyz: &[[f32; 3]],
        indices: &[u32],
        probes: &[GpuDx12RayProbe],
    ) -> Result<Vec<u32>, RhiError> {
        let Some(hw) = &self.hardware else {
            return Err(RhiError::BackendInitFailed);
        };
        self.fence_counter += 1;
        self.breadcrumbs.record(
            self.fence_counter,
            "Dx12DxilComputeInlineRayQuery",
            HardwareQueue::AsyncCompute,
        );
        let mut guard = hw.lock().map_err(|_| RhiError::BackendInitFailed)?;
        guard.execute_hardware_dxr_ray_query_pass(
            dxil_bytes,
            vertices_xyz,
            indices,
            probes,
            self.fence_counter,
        )
    }

    /// Uploads an sRGB `rgba8` (`width * height * 4`) framebuffer into a 256B-aligned
    /// `D3D12_HEAP_TYPE_UPLOAD` buffer, copies it into the current `IDXGISwapChain3` backbuffer via
    /// `ID3D12GraphicsCommandList::CopyTextureRegion`, and presents (`GPU-002`, `GPU-010`).
    ///
    /// # Errors
    /// Returns [`RhiError`] on invalid framebuffer dimensions or `DXGI_ERROR_DEVICE_REMOVED`.
    pub fn present_rgba8_frame(
        &mut self,
        width: u32,
        height: u32,
        rgba8: &[u8],
    ) -> Result<u64, RhiError> {
        if width == 0 || height == 0 || rgba8.len() < (width * height * 4) as usize {
            return Err(RhiError::InvalidDescriptorSlot);
        }
        self.fence_counter += 1;
        self.breadcrumbs.record(
            self.fence_counter,
            "Dx12SwapchainCopyPresent",
            HardwareQueue::Graphics,
        );
        if let Some(hw) = &self.hardware {
            let mut guard = hw.lock().map_err(|_| RhiError::BackendInitFailed)?;
            return guard.present_rgba8_frame(width, height, rgba8, self.fence_counter);
        }
        Ok(self.fence_counter)
    }

    /// Creates a persistent DirectX 12 Ultimate + DXR 1.1 AAAA ray-traced renderer (`Dx12AaaaPipeline`)
    /// from compiled SM 6.6 `DXIL` (`shaders/dx12_aaaa_rt.slang`) and mesh assets (`GPU-002`, `REN-H06`).
    ///
    /// # Errors
    /// Returns [`RhiError`] if live DX12/DXR hardware is unavailable or PSO/BLAS creation fails.
    #[cfg(target_os = "windows")]
    pub fn create_aaaa_pipeline(
        &mut self,
        dxil_bytes: &[u8],
        width: u32,
        height: u32,
        meshes: &[GpuRtMeshAsset],
    ) -> Result<Dx12AaaaPipeline, RhiError> {
        let Some(hw) = &self.hardware else {
            return Err(RhiError::BackendInitFailed);
        };
        self.fence_counter += 1;
        Dx12AaaaPipeline::new(
            Arc::clone(hw),
            dxil_bytes,
            width,
            height,
            meshes,
            self.fence_counter,
        )
    }

    /// Creates a persistent DirectX 12 Ultimate + DXR 1.1 AAAA renderer with integrated SM 6.6
    /// GPU UI/MSDF/overlay compositing (`shaders/dx12_ui_composite.slang`, `GPU-002`, `UI-001`).
    ///
    /// # Errors
    /// Returns [`RhiError`] if live DX12/DXR hardware is unavailable or PSO/BLAS creation fails.
    #[cfg(target_os = "windows")]
    #[allow(clippy::too_many_arguments)]
    pub fn create_aaaa_pipeline_with_ui(
        &mut self,
        dxil_bytes: &[u8],
        ui_dxil_bytes: Option<&[u8]>,
        msdf_atlas_w: u32,
        msdf_atlas_h: u32,
        msdf_atlas_rgba8: &[u8],
        width: u32,
        height: u32,
        meshes: &[GpuRtMeshAsset],
    ) -> Result<Dx12AaaaPipeline, RhiError> {
        let Some(hw) = &self.hardware else {
            return Err(RhiError::BackendInitFailed);
        };
        self.fence_counter += 1;
        Dx12AaaaPipeline::new_with_ui(
            Arc::clone(hw),
            dxil_bytes,
            ui_dxil_bytes,
            msdf_atlas_w,
            msdf_atlas_h,
            msdf_atlas_rgba8,
            width,
            height,
            meshes,
            self.fence_counter,
        )
    }
    /// Executes DirectX 12 Ultimate Two-Phase `Hi-Z` Meshlet Occlusion Culling using a genuine
    /// `ID3D12CommandSignature` + `ID3D12GraphicsCommandList::ExecuteIndirect` (`REN-005`).
    ///
    /// # Errors
    /// Returns [`RhiError`] if live DX12 hardware is unavailable or GPU submission fails.
    #[cfg(target_os = "windows")]
    #[allow(clippy::too_many_arguments)]
    pub fn execute_two_phase_hiz_indirect_cull(
        &mut self,
        phase1_dxil: &[u8],
        phase2_dxil: &[u8],
        view_proj: [[f32; 4]; 4],
        cam_eye: [f32; 3],
        z_near: f32,
        meshlet_spheres: &[[f32; 4]],
        prev_hiz: &[f32],
        curr_hiz: &[f32],
        hiz_width: u32,
        hiz_height: u32,
    ) -> Result<Dx12TwoPhaseCullStats, RhiError> {
        let Some(hw) = &self.hardware else {
            return Err(RhiError::BackendInitFailed);
        };
        self.fence_counter += 1;
        self.breadcrumbs.record(
            self.fence_counter,
            "Dx12TwoPhaseHiZExecuteIndirect",
            HardwareQueue::AsyncCompute,
        );
        let guard = hw.lock().map_err(|_| RhiError::BackendInitFailed)?;
        dx12_vfx_indirect::execute_dx12_two_phase_hiz_indirect_cull(
            &guard,
            phase1_dxil,
            phase2_dxil,
            view_proj,
            cam_eye,
            z_near,
            meshlet_spheres,
            prev_hiz,
            curr_hiz,
            hiz_width,
            hiz_height,
            self.fence_counter,
        )
    }

    /// Allocates a persistent DirectX 12 `DEFAULT`-VRAM `DXGI_FORMAT_BC7_UNORM` `Texture2DArray`
    /// ring supporting incremental per-layer mip streaming (`AST-003`, `GPU-002`).
    ///
    /// # Errors
    /// Returns [`RhiError`] if live DX12 hardware is unavailable or VRAM allocation fails.
    #[cfg(target_os = "windows")]
    pub fn create_bc7_material_array(
        &mut self,
        base_width: u32,
        base_height: u32,
        mip_levels: u32,
        max_layers: u32,
    ) -> Result<Dx12Bc7MaterialArray, RhiError> {
        let Some(hw) = &self.hardware else {
            return Err(RhiError::BackendInitFailed);
        };
        self.fence_counter += 1;
        Dx12Bc7MaterialArray::create(
            Arc::clone(hw),
            base_width,
            base_height,
            mip_levels,
            max_layers,
            self.fence_counter,
        )
    }
}

impl GraphicsDevice for Dx12Device {
    type Encoder = Dx12CommandEncoder;

    fn api(&self) -> BackendApi {
        BackendApi::DirectX12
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
        Dx12CommandEncoder::default()
    }

    fn submit_and_present(&mut self, encoder: Self::Encoder) -> Result<u64, RhiError> {
        self.fence_counter += 1;
        for (&label, &queue) in encoder
            .pass_debug_markers
            .iter()
            .zip(encoder.pass_queues.iter())
        {
            self.breadcrumbs.record(self.fence_counter, label, queue);
        }

        if let Some(hw) = &self.hardware {
            let mut guard = hw.lock().map_err(|_| RhiError::BackendInitFailed)?;
            return guard.submit_frame(self.fence_counter);
        }

        let packet = Dx12SubmissionPacket {
            recorded_passes: encoder.passes_recorded,
            barriers_transitioned: encoder.barriers_recorded + encoder.buffer_barriers_recorded,
            meshlet_groups: encoder.meshlet_groups_dispatched,
            fence_value: self.fence_counter,
        };
        // SAFETY: `packet` is a valid local `#[repr(C)]` struct live for the duration of the FFI call.
        let signaled = unsafe { submit_dx12_command_list_ffi(std::ptr::addr_of!(packet)) };
        Ok(signaled)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use monorok_platform::{Win32Window, WindowConfig};

    #[test]
    fn dx12_device_encodes_meshlets_and_advances_monotone_fence() {
        let mut dev = Dx12Device::default();
        let tex = dev
            .create_texture(&TextureDesc {
                label: "VisBuffer64",
                width: 3840,
                height: 2160,
                mips: 1,
            })
            .unwrap();
        assert_eq!(tex.generation(), 1);
        assert!(dev.capabilities().mesh_shaders);

        let mut enc = dev.begin_frame();
        enc.begin_pass("VisBufferMeshPass", HardwareQueue::Graphics);
        enc.dispatch_meshlets(MeshDispatchArgs {
            group_count_x: 512,
            group_count_y: 1,
            group_count_z: 1,
        });
        enc.end_pass();

        let fence = dev.submit_and_present(enc).unwrap();
        assert_eq!(fence, 1);
        assert_eq!(dev.api(), BackendApi::DirectX12);
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn live_dx12_ultimate_gpu_discovers_capabilities_and_presents_dxgi_swapchain() {
        let Some(mut dx12) = Dx12Device::try_new_hardware(false) else {
            return;
        };
        assert!(dx12.is_hardware_backed());
        assert_ne!(dx12.adapter_name(), "");
        assert_eq!(dx12.device_removed_hresult(), 0);
        println!(
            "Connected live DirectX 12 GPU: {} (PCI {:04x}:{:04x}, VRAM={} MiB, caps={:?})",
            dx12.adapter_name(),
            dx12.pci_ids().0,
            dx12.pci_ids().1,
            dx12.dedicated_vram_bytes() / (1024 * 1024),
            dx12.capabilities()
        );

        if cfg!(target_os = "windows") {
            let mut win = Win32Window::create(
                &WindowConfig {
                    title: "Monorok DX12 Swapchain Test".to_string(),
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

            dx12.attach_surface(&SurfaceDesc {
                hinstance: win.hinstance(),
                hwnd: win.hwnd(),
                width: 640,
                height: 360,
                vsync: true,
                hdr_scrgb: false,
            })
            .unwrap();

            let sample_fb = vec![180u8; 64 * 36 * 4];
            for expected_fence in 1..=3 {
                let f = dx12.present_rgba8_frame(64, 36, &sample_fb).unwrap();
                assert_eq!(f, expected_fence);
            }
            let _vrr = dx12.vrr_tearing_supported();
            if dx12.capabilities().hardware_ray_tracing {
                let verts = [
                    [-1.0, -1.0, 0.0],
                    [1.0, -1.0, 0.0],
                    [0.0, 1.5, 0.0],
                    [0.0, 0.0, -1.5],
                ];
                let indices = [0u32, 1, 2, 0, 2, 3, 1, 3, 2, 0, 3, 1];
                let insts = [
                    [
                        [1.0, 0.0, 0.0, -1.5],
                        [0.0, 1.0, 0.0, 0.0],
                        [0.0, 0.0, 1.0, 0.0],
                    ],
                    [
                        [1.0, 0.0, 0.0, 1.5],
                        [0.0, 1.0, 0.0, 0.5],
                        [0.0, 0.0, 1.0, -0.5],
                    ],
                ];
                let dxr_stats = dx12
                    .build_hardware_dxr_scene(&verts, &indices, &insts)
                    .unwrap();
                println!("Built live DXR 1.1 BLAS + TLAS: {dxr_stats:?}");
                assert_ne!(dxr_stats.blas_gpu_va, 0);
                assert_ne!(dxr_stats.tlas_gpu_va, 0);
                assert!(dxr_stats.blas_prebuild_bytes >= 256);
                assert!(dxr_stats.tlas_prebuild_bytes >= 256);
                assert!(dxr_stats.blas_compacted_bytes > 0);
                assert!(dxr_stats.tlas_compacted_bytes > 0);

                // Live DirectX 12 SM 6.5 DXIL Compute PSO + DXR 1.1 Inline `TraceRayInline` execution!
                let mut compiler = monorok_shader::SlangCompiler::discover();
                if compiler.is_available() {
                    let shaders_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                        .parent()
                        .unwrap()
                        .parent()
                        .unwrap()
                        .join("shaders");
                    let dxil = compiler
                        .compile_file(
                            &shaders_dir.join("dx12_dxr_rayquery.slang"),
                            Some(&shaders_dir),
                            "csDx12RayQuery",
                            monorok_shader::ShaderStage::Compute,
                            monorok_shader::ShaderTarget::DxilSm6_6,
                        )
                        .unwrap();
                    let tri_verts = [[-2.0, -2.0, 0.0], [2.0, -2.0, 0.0], [0.0, 2.0, 0.0]];
                    let tri_indices = [0u32, 1, 2];
                    let probes = [
                        GpuDx12RayProbe {
                            origin: [0.0, 0.0, 3.0],
                            t_min: 0.01,
                            direction: [0.0, 0.0, -1.0],
                            t_max: 10.0,
                        },
                        GpuDx12RayProbe {
                            origin: [5.0, 5.0, 3.0],
                            t_min: 0.01,
                            direction: [0.0, 0.0, -1.0],
                            t_max: 10.0,
                        },
                    ];
                    let vis = dx12
                        .execute_hardware_dxr_ray_query_pass(
                            &dxil.bytecode,
                            &tri_verts,
                            &tri_indices,
                            &probes,
                        )
                        .unwrap();
                    println!("Executed live DX12 DXIL + DXR 1.1 TraceRayInline: vis={vis:?}");
                    assert_eq!(vis, vec![0, 1]);

                    // Live DirectX 12 Ultimate AAAA Ray-Tracing Pipeline (`shaders/dx12_aaaa_rt.slang`)!
                    let aaaa_dxil = compiler
                        .compile_file(
                            &shaders_dir.join("dx12_aaaa_rt.slang"),
                            Some(&shaders_dir),
                            "csDx12AaaaPrimaryPbrGiPost",
                            monorok_shader::ShaderStage::Compute,
                            monorok_shader::ShaderTarget::DxilSm6_6,
                        )
                        .unwrap();
                    let aaaa_ui_dxil = compiler
                        .compile_file(
                            &shaders_dir.join("dx12_ui_composite.slang"),
                            Some(&shaders_dir),
                            "csDx12CompositeUiAndMsdf",
                            monorok_shader::ShaderStage::Compute,
                            monorok_shader::ShaderTarget::DxilSm6_6,
                        )
                        .unwrap();
                    let aaaa_fsr_dxil = compiler
                        .compile_file(
                            &shaders_dir.join("temporal_upscale_fsr.slang"),
                            Some(&shaders_dir),
                            "csFsrEasuRcasUpscale",
                            monorok_shader::ShaderStage::Compute,
                            monorok_shader::ShaderTarget::DxilSm6_6,
                        )
                        .unwrap();
                    let mut dx12_bc7 = dx12.create_bc7_material_array(8, 8, 2, 4).unwrap();
                    dx12_bc7
                        .upload_layer_mips(0, &[(8, 8, vec![0xAA; 64]), (4, 4, vec![0x55; 16])])
                        .unwrap();
                    assert_eq!(dx12_bc7.uploaded_layers(), 1);
                    let quad_mesh = GpuRtMeshAsset {
                        positions: vec![
                            [-2.0, -2.0, 0.0],
                            [2.0, -2.0, 0.0],
                            [2.0, 2.0, 0.0],
                            [-2.0, 2.0, 0.0],
                        ],
                        normals: vec![[0.0, 0.0, 1.0]; 4],
                        uvs: vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
                        indices: vec![0, 1, 2, 0, 2, 3],
                    };
                    let mut dx12_aaaa = dx12
                        .create_aaaa_pipeline_with_ui(
                            &aaaa_dxil.bytecode,
                            Some(&aaaa_ui_dxil.bytecode),
                            4,
                            4,
                            &[255u8; 64],
                            64,
                            36,
                            &[quad_mesh],
                        )
                        .unwrap();
                    assert_eq!(dx12_aaaa.per_frame_dx12_allocations(), 0);
                    assert!(dx12_aaaa.is_default_vram_resident());
                    dx12_aaaa
                        .enable_fsr_upscaler(&aaaa_fsr_dxil.bytecode)
                        .unwrap();
                    let id4 = [
                        [1.0, 0.0, 0.0, 0.0],
                        [0.0, 1.0, 0.0, 0.0],
                        [0.0, 0.0, 1.0, 0.0],
                        [0.0, 0.0, 0.0, 1.0],
                    ];
                    let uni = GpuAaaaFrameUniforms {
                        view_proj: id4,
                        prev_view_proj: id4,
                        camera_eye_fov: [0.0, 0.0, 4.0, 0.55],
                        camera_forward_aspect: [0.0, 0.0, -1.0, 64.0 / 36.0],
                        camera_right_exposure: [1.0, 0.0, 0.0, 0.0],
                        camera_up_time: [0.0, 1.0, 0.0, 1.0],
                        sun_dir_lux: [0.3, 0.6, 0.7, 3.5],
                        sun_color_fog_density: [1.0, 0.95, 0.88, 0.002],
                        fog_params: [0.05, 0.6, 0.2, 1.0],
                        post_params0: [0.1, 0.0, 0.1, 0.0],
                        post_params1: [4.0, 0.0, 0.0, 1.0],
                        fog_color_start: [-1.0, 0.0, 0.0, 0.0],
                        color_grade_params: [0.0, 1.0, 1.0, 0.0],
                        counts_and_flags: [64, 36, 1 << 16, 0],
                        ..GpuAaaaFrameUniforms::default()
                    };
                    let inst = GpuRtMeshInstance::stationary(
                        0,
                        0,
                        1,
                        [
                            [1.0, 0.0, 0.0, 0.0],
                            [0.0, 1.0, 0.0, 0.0],
                            [0.0, 0.0, 1.0, 0.0],
                        ],
                    );
                    let mat = GpuAaaaMaterial {
                        base_color: [0.85, 0.25, 0.15, 1.0],
                        emissive_metallic: [0.05, 0.01, 0.0, 0.2],
                        rough_uv_cutoff_coat: [0.35, 1.0, 0.0, 0.2],
                        coat_rough_sheen_subsurf: [0.1, 0.5, 0.0, 0.0],
                        tiles: [0, 1, 2, 0],
                        splat_detail_tiles: [0; 4],
                        splat_params: [0.0; 4],
                    };
                    let rb = dx12_aaaa
                        .render_frame(&uni, &[inst], &[mat], &[], true, true)
                        .unwrap()
                        .unwrap();
                    assert_eq!(rb.len(), 64 * 36 * 4);
                    let center_px = ((18 * 64 + 32) * 4) as usize;
                    assert!(rb[center_px] > rb[center_px + 2]); // Warm lit red/orange quad at screen center!
                    assert_eq!(dx12_aaaa.frames_rendered(), 1);

                    // Validate GPU UI quad + textured/rotated 2D sprite compositing, `append_meshes`,
                    // deformable `BLAS` refits (`update_deformable_mesh`), and `resize_attachments`!
                    let mut green_tile = [0u8; 4 * 4 * 4];
                    for px in green_tile.chunks_exact_mut(4) {
                        px.copy_from_slice(&[12, 245, 28, 255]);
                    }
                    dx12_aaaa
                        .upload_pbr_atlas_tile(7, 4, 4, &green_tile)
                        .unwrap();

                    let mut ui_quad_bytes = [0u8; 128];
                    for (i, v) in [
                        0.0f32, 0.0, 16.0, 16.0, // quad 0: rectPx
                        0.0, 0.2, 1.0, 1.0, // blue fillRgba
                        1.0, 1.0, 1.0, 0.0, // borderRgba
                        0.0, 0.0, 0.0, 0.0, // mode 0 = UI rounded rect
                        20.0, 4.0, 16.0, 16.0, // quad 1: textured rotated sprite rectPx
                        1.0, 1.0, 1.0, 1.0, // white sprite tint
                        0.0, 0.0, 1.0, 1.0, // uvRect
                        0.15, 0.0, 1.0, 7.0, // rotRad = 0.15, flags = 0, mode = 1.0, tile = 7
                    ]
                    .into_iter()
                    .enumerate()
                    {
                        ui_quad_bytes[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
                    }
                    let rb_ui = dx12_aaaa
                        .render_frame_with_ui(
                            &uni,
                            &[inst],
                            &[mat],
                            &[],
                            Some(&Dx12UiCompositeDesc {
                                ui_quad_count: 2,
                                ui_quads_bytes: &ui_quad_bytes,
                                ..Dx12UiCompositeDesc::default()
                            }),
                            false,
                            true,
                        )
                        .unwrap()
                        .unwrap();
                    let top_left = ((4 * 64 + 4) * 4) as usize;
                    assert!(rb_ui[top_left + 2] > rb_ui[top_left]); // GPU UI quad painted crisp blue at (4,4)!
                    let sprite_center = ((12 * 64 + 28) * 4) as usize;
                    assert!(
                        rb_ui[sprite_center + 1] > 180
                            && rb_ui[sprite_center + 1] > rb_ui[sprite_center]
                    ); // Textured rotated sprite painted green!
                    let dx12_timings = dx12_aaaa.last_gpu_timings();
                    assert!(
                        dx12_timings.total_gpu_ms > 0.0 && !dx12_timings.modern_tier_active,
                        "expected positive DirectX 12 hardware timestamp telemetry: {dx12_timings:?}"
                    );

                    let extra_tri = GpuRtMeshAsset {
                        positions: vec![[-0.5, -0.5, 0.5], [0.5, -0.5, 0.5], [0.0, 0.5, 0.5]],
                        normals: vec![[0.0, 0.0, 1.0]; 3],
                        uvs: vec![[0.0, 0.0], [1.0, 0.0], [0.5, 1.0]],
                        indices: vec![0, 1, 2],
                    };
                    dx12_aaaa.append_meshes(&[extra_tri]).unwrap();
                    assert_eq!(dx12_aaaa.mesh_count(), 2);
                    let deformed_pos = [[-0.5, -0.4, 0.5], [0.5, -0.4, 0.5], [0.0, 0.6, 0.5]];
                    dx12_aaaa
                        .update_deformable_mesh(
                            1,
                            &deformed_pos,
                            &deformed_pos,
                            &[[0.0, 0.0, 1.0]; 3],
                        )
                        .unwrap();
                    assert_eq!(dx12_aaaa.blas_refits_executed(), 1);

                    dx12_aaaa.resize_attachments(640, 360).unwrap();
                    assert_eq!(dx12_aaaa.extent(), (640, 360));
                    assert_eq!(dx12_aaaa.resizes_executed(), 1);
                    dx12_aaaa.set_render_scale(0.5, 0.45);
                    let mut uni_640 = uni;
                    uni_640.counts_and_flags[0] = 640;
                    uni_640.counts_and_flags[1] = 360;
                    let zero_copy_res = dx12_aaaa
                        .render_frame(&uni_640, &[inst], &[mat], &[], true, false)
                        .unwrap();
                    assert!(zero_copy_res.is_none());
                    assert_eq!(dx12_aaaa.zero_copy_presents(), 1);
                    assert_eq!(dx12_aaaa.mesh_streams_executed(), 1);

                    // Validate DirectX 12 Ultimate `ExecuteIndirect` Two-Phase `Hi-Z` disocclusion
                    // rescue + `65,536`-slot persistent `Dx12GpuVfxPool` (`shaders/dx12_vfx_indirect.slang`)!
                    let vfx_ind_path = shaders_dir.join("dx12_vfx_indirect.slang");
                    let p1_dxil = compiler
                        .compile_file(
                            &vfx_ind_path,
                            Some(&shaders_dir),
                            "csDx12ClassifyMeshletsPhase1",
                            monorok_shader::ShaderStage::Compute,
                            monorok_shader::ShaderTarget::DxilSm6_6,
                        )
                        .unwrap();
                    let p2_dxil = compiler
                        .compile_file(
                            &vfx_ind_path,
                            Some(&shaders_dir),
                            "csDx12RetestDisoccludedPhase2",
                            monorok_shader::ShaderStage::Compute,
                            monorok_shader::ShaderTarget::DxilSm6_6,
                        )
                        .unwrap();
                    // Projection mapping world Z into clip.w = -z (`camEye = (0,0,0)` looking `-Z`, `zNear = 1.0`):
                    //   sphere 0 at `(0, 0, -2)` (`r = 0.2`) -> `nearDepthZ = 1.8`, `revZ = 0.555`
                    //   sphere 1 at `(0, 0, -10)` (`r = 0.2`) -> `nearDepthZ = 9.8`, `revZ = 0.102`
                    //   sphere 2 at `(0, 0, +5)` (`r = 0.2`) -> behind camera (`frustumRejected`)!
                    // With `prev_hiz = [0.40]` (`occluder at z = -2.5`), sphere 0 passes Phase 1 and
                    // sphere 1 is occluded into Phase 2; when `curr_hiz = [0.05]` (occluder moved away!),
                    // `ExecuteIndirect` dispatches Phase 2 and rescues sphere 1!
                    let test_vp = [
                        [1.0, 0.0, 0.0, 0.0],
                        [0.0, 1.0, 0.0, 0.0],
                        [0.0, 0.0, 0.0, -1.0],
                        [0.0, 0.0, 1.0, 0.0],
                    ];
                    let cull_stats = dx12
                        .execute_two_phase_hiz_indirect_cull(
                            &p1_dxil.bytecode,
                            &p2_dxil.bytecode,
                            test_vp,
                            [0.0, 0.0, 0.0],
                            1.0,
                            &[
                                [0.0, 0.0, -2.0, 0.2],
                                [0.0, 0.0, -10.0, 0.2],
                                [0.0, 0.0, 5.0, 0.2],
                            ],
                            &[0.40; 4],
                            &[0.05; 4],
                            2,
                            2,
                        )
                        .unwrap();
                    assert_eq!(cull_stats.phase1_visible_count, 1);
                    assert_eq!(cull_stats.phase2_occluded_candidates, 1);
                    assert_eq!(cull_stats.phase2_disoccluded_rescued, 1);

                    let vfx_clr = compiler
                        .compile_file(
                            &vfx_ind_path,
                            Some(&shaders_dir),
                            "csDx12ClearVfxTiles",
                            monorok_shader::ShaderStage::Compute,
                            monorok_shader::ShaderTarget::DxilSm6_6,
                        )
                        .unwrap();
                    let vfx_stp = compiler
                        .compile_file(
                            &vfx_ind_path,
                            Some(&shaders_dir),
                            "csDx12StepAndBinVfxParticles",
                            monorok_shader::ShaderStage::Compute,
                            monorok_shader::ShaderTarget::DxilSm6_6,
                        )
                        .unwrap();
                    let vfx_cmp = compiler
                        .compile_file(
                            &vfx_ind_path,
                            Some(&shaders_dir),
                            "csDx12CompositeVfxTiles",
                            monorok_shader::ShaderStage::Compute,
                            monorok_shader::ShaderTarget::DxilSm6_6,
                        )
                        .unwrap();
                    dx12_aaaa
                        .enable_gpu_vfx_pool(
                            &vfx_clr.bytecode,
                            &vfx_stp.bytecode,
                            &vfx_cmp.bytecode,
                        )
                        .unwrap();
                    assert!(dx12_aaaa.has_gpu_vfx_pool());
                    dx12_aaaa.queue_gpu_vfx_emitters(
                        &[GpuVfxEmitterCmd {
                            origin_spread: [0.0, 0.0, 1.0, 0.35],
                            dir_speed_min: [0.0, 1.0, 0.0, 1.5],
                            gravity_speed_max: [0.0, -9.81, 0.0, 3.0],
                            physics_params: [0.1, 0.0, 1.0, 0.5],
                            life_size_floor: [1.5, 0.12, 0.02, -10.0],
                            tint_rgba: [1.0, 0.65, 0.15, 1.0],
                            pool_range: [0, 4_096, 0, 512],
                            stretch_seed_blend: [0, 42, 0, 0],
                        }],
                        1.0 / 60.0,
                    );
                    let vfx_rb = dx12_aaaa
                        .render_frame(&uni_640, &[inst], &[mat], &[], false, true)
                        .unwrap()
                        .unwrap();
                    assert_eq!(vfx_rb.len(), 640 * 360 * 4);
                }
            }
            assert_eq!(dx12.device_removed_hresult(), 0);
        }
    }
}
