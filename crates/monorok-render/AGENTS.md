# Local Agent Guide — Tiered Renderer & Shaders (`monorok-render` + `shaders/`)

> Covers backend-agnostic rendering (`crates/monorok-render/`) and its paired Slang shaders (`shaders/`).

## Local Commands

- Targeted test: `cargo test -p monorok-render -p monorok-shader <test_name> -- --nocapture`
- Feature-matrix check: `cargo test -p monorok --no-default-features && cargo clippy -p monorok-render -p monorok-shader --all-targets --all-features -- -D warnings`

## Module Map (`gpu_runtime` Facade Split)

- `src/gpu_runtime.rs`: Thin facade re-exporting `FrameOutcome`, `engine_shaders_dir()`, SIMD frustum culling, and backend caches.
- `src/frustum_cull.rs`: Backend-agnostic SIMD sphere perspective culling (`cull_spheres_perspective_simd4`, `cull_spheres_perspective_simd8`).
- `src/vk_runtime_cache.rs`: `WindowedPersistentGpuCache` Vulkan 1.3 persistent runtime cache.
- `src/dx12_runtime_cache.rs`: `Dx12PersistentGpuCache` DirectX 12 Ultimate persistent runtime cache.

## Non-Negotiable Invariants & Landmines

- **Strict `#![forbid(unsafe_code)]`:** `monorok-render` and `monorok-shader` contain zero `unsafe`; GPU FFI belongs only in `monorok-rhi-{vk,dx12,metal}`.
- **3-Tier & Feature Isolation (`REN-001`):** Respect `tier-lite`, `tier-modern`, `tier-high-end`, `shaders`, and `backend-*` Cargo features plus runtime `RenderTier::resolve(caps)` fallback. Every change must compile under both `--no-default-features` and `--all-features`.
- **Static `SHD-004` ABI Parity:** Any edit to `shaders/modules/shared_pod.slang` or `shaders/common.slang` requires matching `#[repr(C, align(16))]` Rust structs and compile-time `const _: () = assert!(size_of::<...>() == ...)` guards in `crates/monorok-rhi/src/renderer_types.rs` and `crates/monorok-shader/src/lib.rs`.
- **Zero-Alloc Frame Prep & Pipeline Space:** Reuse scratch buffers (`frame_prep.rs` `*_into` APIs) across Vulkan and DX12. Preserve right-handed `+Y` up / `-Z` forward, Reverse-Z `[1.0, 0.0]`, Linear Rec.709 HDR -> AgX/ACES -> UI composite, and `FrameGraph` dead-pass culling + transient aliasing (`RG-001..008`).
- **Slang Toolchain Quirks:** `ShaderTarget::DxilSm6_6` passes `-profile sm_6_5`; `.mrkpso` cache hashing only tracks the target `.slang` file, `common.slang`, and `shaders/modules/*.slang`; `monorok-shader` compiler tests early-return silently when `slangc` is not installed.
