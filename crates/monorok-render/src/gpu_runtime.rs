//! Facade module re-exporting GPU runtime orchestration caches, shader path resolution,
//! and backend-agnostic SIMD frustum culling (`REN-H02`..`REN-H06`, `GPU-001`, `GPU-002`).

#[cfg(all(feature = "backend-dx12", feature = "shaders", target_os = "windows"))]
pub use crate::dx12_runtime_cache::Dx12PersistentGpuCache;
pub use crate::frustum_cull::{cull_spheres_perspective_simd4, cull_spheres_perspective_simd8};
#[cfg(all(
    feature = "backend-vulkan",
    feature = "shaders",
    any(target_os = "windows", target_os = "linux")
))]
pub use crate::vk_runtime_cache::WindowedPersistentGpuCache;

/// Resolves the engine's `.slang` shader directory (`./shaders` if present, otherwise Monorok's
/// Cargo Git-checkout `shaders/` folder) so downstream games find all built-in shaders automatically.
#[must_use]
pub fn engine_shaders_dir() -> std::path::PathBuf {
    let local = std::path::Path::new("shaders");
    if local.join("common.slang").is_file() {
        return local.to_path_buf();
    }
    std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(std::path::Path::parent)
        .map_or_else(|| local.to_path_buf(), |root| root.join("shaders"))
}

/// Output of `WindowedPersistentGpuCache::render_frame` and `Dx12PersistentGpuCache::render_frame`.
#[cfg(all(
    feature = "shaders",
    any(
        all(
            feature = "backend-vulkan",
            any(target_os = "windows", target_os = "linux")
        ),
        all(feature = "backend-dx12", target_os = "windows")
    )
))]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FrameOutcome {
    /// Frame executed & presented directly on GPU via zero-copy `vkCmdCopyBufferToImage`.
    PresentedZeroCopy,
    /// Frame executed on GPU and read back to CPU (`RGBA8`) for screenshot saving or off-screen testing.
    ReadbackRgba(Vec<u8>),
    /// Hardware ray tracing unavailable; caller should use software fallback presenter.
    Unavailable,
}
