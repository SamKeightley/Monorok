#![forbid(unsafe_code)]
//! `monorok-rhi`: Thin, zero-overhead Safe Rust Render Hardware Interface sitting
//! directly above DirectX 12, Vulkan 1.3, and Apple Metal 3.

use monorok_core::GenerationId;

pub type BufferHandle = GenerationId;
pub type TextureHandle = GenerationId;
pub type PipelineHandle = GenerationId;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BackendApi {
    DirectX12,
    Vulkan13,
    Metal3,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HardwareQueue {
    Graphics,
    AsyncCompute,
    Transfer,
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
    Present,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResourceBarrier {
    pub texture: TextureHandle,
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

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BufferDesc {
    pub label: &'static str,
    pub size_bytes: u64,
    pub cpu_visible: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RhiError {
    OutOfDeviceMemory,
    BackendInitFailed,
    InvalidDescriptorSlot,
}

/// Safe command encoder trait implemented by each platform HAL crate.
pub trait CommandEncoder {
    fn begin_pass(&mut self, label: &'static str, queue: HardwareQueue);
    fn transition_barriers(&mut self, barriers: &[ResourceBarrier]);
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
    fn create_texture(&mut self, desc: &TextureDesc) -> Result<TextureHandle, RhiError>;
    fn create_buffer(&mut self, desc: &BufferDesc) -> Result<BufferHandle, RhiError>;
    fn begin_frame(&mut self) -> Self::Encoder;
    fn submit_and_present(&mut self, encoder: Self::Encoder) -> Result<u64, RhiError>;
}
