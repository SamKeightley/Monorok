//! Dynamically loaded Vulkan 1.3 Hardware Abstraction Layer (`vulkan-1.dll`) with zero external
//! crates (`GEN-004`, `GPU-001`..`GPU-008`).
//!
//! Supports:
//! - Physical GPU discovery (`VkPhysicalDeviceProperties`, extensions, timeline semaphores).
//! - Real `VkDevice` + hardware Timeline `VkSemaphore` (`VK_SEMAPHORE_TYPE_TIMELINE`).
//! - Live Slang SPIR-V 1.5 compute shader execution (`VkShaderModule` + `VkComputePipeline`)
//!   and VRAM buffer readback (`visbuffer_cull.slang`).
//! - Real Win32 `VkSurfaceKHR` + `VkSwapchainKHR` image acquisition, transition, clear, and present.

#[cfg(not(any(target_os = "windows", target_os = "linux")))]
use monorok_rhi::{DeviceCapabilities, RhiError, SurfaceDesc};

#[cfg(any(target_os = "windows", target_os = "linux"))]
pub(crate) mod imp;

#[cfg(not(any(target_os = "windows", target_os = "linux")))]
mod stub;

#[cfg(any(target_os = "windows", target_os = "linux"))]
pub(crate) use imp::VulkanHardwareRuntime;

#[cfg(not(any(target_os = "windows", target_os = "linux")))]
pub(crate) use stub::VulkanHardwareRuntime;
