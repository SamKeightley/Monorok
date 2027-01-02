# 0002: Modular Slang AAA RT Passes, Persistent Threading & Staging Rings, Zero-Alloc Deformable Scene API, and Workspace-Wide Parnas Modularization

- **Status:** Accepted
- **Date:** 2027-01-02

## Context

Following the 7-layer DIP DAG & `[profile.release-dist]` baseline (ADR `0001`), scaling Monorok to full AAA rendering and downstream production games (including `Noolith`) surfaced four coupled bottlenecks:

1. **Monolithic Shaders & Missing AAA RT Passes:** `shaders/pbr_gi_post.slang` exceeded 6,700 lines, hindering incremental Slang maintenance while shadowed volumetric froxel fog, hybrid SSR+RTGI, volumetric god-rays/Dual-Kawase bloom, dynamic rain wetness/puddles, and GPU foliage wind with inline BLAS refits were incomplete or tightly coupled.
2. **Per-Frame Deformable Mesh Allocations & Editor Bloat:** Updating deforming meshes in `EngineAssetStore` previously required allocating fresh `Vec` buffers per frame (recorded downstream as Noolith `AR-001`), and shipping builds lacked fine-grained `editor` / `dev-overlay` feature gates to strip interactive editor tooling.
3. **CPU/GPU Submission & Audio Contention:** High-entity scenes needed persistent zero-spawn parallel scheduling (`JobPool`), SIMD FMA acceleration, parallel physics narrowphase + graph-colored island solving, parallel `PreparedFrameScene` culling/LOD extraction, a persistent 32 MiB `VkStagingRing` + dedicated `Transfer`/`AsyncCompute` queues, and a lock-free SPSC `AudioCmdRing` paired with 32-lane SIMD voice filtering to eliminate mutex contention on the audio callback thread.
4. **Source File Maintainability:** Over a dozen non-test Rust modules across the workspace had grown past `1,500–3,000` lines, increasing cognitive load and merge conflict risk across parallel subsystem work.

## Decision

1. **Modularize Slang Shaders & Deliver 5 AAA RT Passes:**
   - Extract 8 cohesive shader modules under `shaders/modules/` (`bsdf_disney.slang`, `froxel_fog_core.slang`, `gbuffer_packing.slang`, `material_eval.slang`, `rt_lighting.slang`, `sky_atmosphere.slang`, `svgf_post.slang`, `volumetrics_precip.slang`) plus `shaders/froxel_fog_rt.slang`, tracked transitively by `SlangCompiler` `.mrkpso` cache hashing.
   - Implement 5 hardware-accelerated AAA passes in `monorok-rhi-vk`: (a) shadowed RT Froxel volumetric fog, (b) hybrid SSR + RTGI fallback, (c) volumetric god-rays + Dual-Kawase bloom, (d) dynamic rain wetness/puddles, and (e) GPU foliage wind deformation with inline `ALLOW_UPDATE` BLAS refits.
2. **Add Zero-Alloc Deformable Mesh Slice/In-Place API & Feature Gates:**
   - Add `EngineAssetStore::{update_deformable_mesh_slices, update_deformable_mesh_with_uvs_and_colors_slices, mutate_deformable_mesh_in_place}` so callers stream or mutate deformable vertex/normal/UV/color buffers with zero per-frame heap allocations (retiring Noolith `AR-001`).
   - Gate `CreatorEditor` and `LiveInspectorOverlay` behind explicit `editor = ["ui", "physics"]` and `dev-overlay = ["ui"]` Cargo features on `monorok`.
3. **Adopt Persistent Threading, SIMD FMA, 32 MiB `VkStagingRing`, Async Queues & Lock-Free `AudioCmdRing`:**
   - Standardize deterministic parallel work on the persistent `JobPool` (`monorok-core`), SIMD FMA (`F32x4`/`F32x8` in `monorok-math`), parallel narrowphase + graph-colored island solving (`monorok-physics`), parallel `PreparedFrameScene` with dense `MeshCullMeta`/inline LOD (`monorok-render`), parallel `NavMesh::find_paths_parallel` (`monorok-ai`), and parallel `evaluate_rigs_parallel` (`monorok-anim`).
   - Route Vulkan runtime uploads and compute overlap through a persistent 32 MiB `VkStagingRing` plus dedicated `Transfer` and `AsyncCompute` hardware queues (`monorok-rhi-vk`).
   - Decouple the game thread from the WASAPI audio thread with a lock-free SPSC `AudioCmdRing<AudioMixerCommand>` + `AudioScenePlanner` (`monorok`) feeding 4×8 (`32`-lane) SIMD `BiquadLowpassBank8` lowpass banks and deferred spatial parameter flushing (`monorok-audio`).
4. **Enforce Workspace-Wide Parnas Modularization (`<= 1,450` LOC per non-test `.rs` file):**
   - Split all `> 1,500`-line non-test Rust files across `monorok-ecs`, `monorok-physics`, `monorok-audio`, `monorok-script`, `monorok-anim`, `monorok-shader`, `monorok-ai`, `monorok-cli`, `monorok-rhi-vk`, `monorok-rhi-dx12`, `monorok-render`, `monorok-scene`, and `monorok` into cohesive information-hiding submodules while preserving `100%` of existing `pub` APIs via `pub use` re-exports, `#![forbid(unsafe_code)]` on all 25 safe crates, and full determinism (`DET-001`..`DET-004`).

## Alternatives Considered

- **Keep monolithic `.slang` and `.rs` files and tune only hot loops:** Leaves multi-thousand-line shaders and Rust modules hard to review, causes merge conflicts across parallel tracks, and risks hidden cross-concern coupling.
- **Keep `Mutex`-guarded audio updates and per-frame `Vec` deformable uploads:** Risks audio glitches under frame spikes and preserves per-frame heap churn (`AR-001`) in downstream games.
- **Introduce third-party threading (`rayon`) or ring-buffer crates:** Violates `GEN-004` (zero external Rust crates) and deterministic canonical reduction guarantees (`DET-004`).

## Consequences

- **Positive:** Higher visual fidelity (5 AAA RT/volumetric passes), zero-alloc deformable mesh streaming (retiring Noolith `AR-001`), glitch-free lock-free SPSC audio + 32-lane SIMD DSP, lower frame-prep/upload latency via `VkStagingRing` + `PreparedFrameScene` + persistent `JobPool`, leaner feature-gated binaries (`editor`/`dev-overlay`), and every non-test `.rs` file kept under `1,450` lines with zero breaking public API changes.
- **Trade-offs / Risks:** More submodules increase file count slightly and require keeping `pub use` facade re-exports synchronized when adding new public items; Slang include-hash tests must remain in CI so edits to `shaders/modules/*.slang` always invalidate `.mrkpso` caches.
