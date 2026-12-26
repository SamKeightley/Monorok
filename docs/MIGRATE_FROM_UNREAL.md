# Migrating from Unreal Engine 5 to Monorok (`D-015`)

Monorok brings modern GPU-driven rendering concepts familiar to **Unreal Engine 5** developers—virtualized meshlet LOD DAGs, a 64-bit Visibility Buffer, 16K Virtual Shadow Maps, hardware `RayQuery` / `DXR 1.1` global illumination, and instant Play-in-Editor—into a **Safe Rust** workspace (`MIT OR Apache-2.0`) with ~30-second clean LTO release builds, zero external crate dependencies, and `< 2.00 MiB` (`1,803.5 KiB (--profile release-dist)`) standalone executables.

**Prerequisites:** Rust `1.85+`, a Vulkan 1.3 or DirectX 12 Ultimate GPU (or headless CI mode), and a local clone of the Monorok workspace.
**Verify:** Run `cargo run --release -p monorok-cli -- editor --headless` and `cargo build --profile release-dist -p game-bastion` — expect a clean headless check and a shipping binary under `2.00 MiB`.

## Concept Mapping

| Unreal Engine 5 | Monorok Engine (`v0.21.0`) |
| :--- | :--- |
| `UWorld` / `ULevel` (`.umap`) | `monorok_scene::Scene` + `SceneManager` (Git-diffable `.mrks` text → zero-parse `.mrk` binary) |
| `AActor` + `USceneComponent` hierarchy | `Entity` (`EntityView`) + `SceneNode` / `LocalTransform` + `Parent` 3D TRS hierarchy |
| `UActorComponent` + `UPROPERTY()` reflection | Custom ECS components + `ReflectionRegistry` (`ComponentMeta` / `FieldMeta`) |
| Blueprints / Gameplay C++ | Hot-reloadable typed **Luau** (`scripts/*.luau`), C# (`api/monorok_bindings.cs`), or `monorok::Game` in Safe Rust |
| **Nanite** virtualized cluster geometry | `MeshletCluster` (`≤ 64`v / `≤ 124`t) + crack-free `MeshletLodDag` + Two-Phase Reverse-Z `Hi-Z` culling |
| **Lumen** Hardware Ray Tracing + Surface Cache | `VulkanRenderer` & `Dx12Renderer` (`ReSTIR DI/GI` + 5-cascade `SHARC` GI + `ReBLUR` + `13×13` À-Trous SVGF) |
| **Virtual Shadow Maps (VSM)** | `VirtualShadowMapCache` (4-cascade `16K × 16K` virtual pages + `SpeculativeSectorStreamer` corner prefetch) |
| **TSR** / Upscaling | GPU `FSR 1.0 EASU+RCAS` (`set_render_scale` `0.50..=1.0`) + temporal motion-vector reprojection |
| **Substrate** / Material Graph → HLSL | `PhysicalSubstance` SI tensor + `RuntimeMaterialDesc` (Disney BSDF, Cauchy dispersion, thin-film iridescence) + `MaterialGraph` → **Slang** |
| **Render Dependency Graph (RDG)** | `FrameGraph` (dead-pass culling, automatic Enhanced Barriers + UAV hazards, transient VRAM aliasing) |
| **Chaos Physics** & Destruction | Deterministic 6-DOF `PhysicsWorld` (`Dual BVH`, parallel islands, `VehicleConstraint`, `Ragdoll`, Voronoï fracture, `StructuralEquilibriumGraph`) |
| **MetaSounds** / Spatial Audio | `monorok-audio` (3D Pinna HRTF, `AcousticPortalGraph` diffraction, Sabine `RT60`, Hadamard FDN, Kirchhoff modal & aeroacoustic synthesis) |
| **Unreal Editor** + Play-in-Editor (PIE) | `monorok-cli editor` (immediate-mode Creator Studio, `< 0.3 ms` `F5` PIE), `monorok-cli studio`, & in-window `F12` `LiveInspectorOverlay` (1-px GPU picking, 3D gizmos, 64-step Undo/Redo, `< 1 ms` PIE restore) |
