# Local Agent Guide — Audited GPU HAL (`monorok-rhi-vk`)

> Applies to `crates/monorok-rhi-vk/` and mirrors the same audited-HAL rules for `crates/monorok-rhi-dx12/`, `crates/monorok-rhi-metal/`, and `crates/monorok-platform/`.

## Local Commands

- Targeted test: `cargo test -p monorok-rhi-vk <test_name> -- --nocapture`
- Crate check & lint: `cargo clippy -p monorok-rhi-vk --all-targets --all-features -- -D warnings`
- Cross-OS headless check (CI parity): `cargo test -p monorok-rhi-vk`

## Non-Negotiable Invariants & Landmines

- **Unsafe Quarantine:** Keep `#![deny(unsafe_op_in_unsafe_fn)]` at line 1 of `src/lib.rs`. Every `unsafe` block MUST carry a specific `// SAFETY:` comment (`clippy::undocumented_unsafe_blocks = "deny"`). Never leak raw pointers or `unsafe` requirements to safe callers.
- **Zero External Crates:** Load `vulkan-1.dll` / `libvulkan.so.1` dynamically via OS loader APIs—never introduce `ash`, `wgpu`, or external FFI bindings.
- **Zero-Stall 2-Frame Ring (`FRAMES_IN_FLIGHT = 2`):** Steady-state rendering and inline `append_meshes` / `BLAS` / `BC7` uploads must retire through `N - 2` fence/timeline staging rings. Never add per-frame GPU allocations or `vkQueueWaitIdle` / `wait_idle` stalls in the frame loop.
- **OS `cfg` Hygiene:** Gate Vulkan runtime modules with `#[cfg(any(target_os = "windows", target_os = "linux"))]` (and DX12 modules with `#[cfg(target_os = "windows")]`) so headless Linux CI compiles and passes without a display or GPU.
- **Shader ABI Lockstep:** Descriptor bindings, push constants, and `#[repr(C, align(16))]` uniform/storage layouts must stay bit-identical to `crates/monorok-rhi/src/renderer_types.rs` and `shaders/modules/shared_pod.slang`.
