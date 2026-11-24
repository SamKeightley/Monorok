# Migrating from Unreal Engine 5 to Monorok (`D-015`)

Monorok delivers Unreal Engine 5–class modern GPU architecture (virtualized meshlet LOD DAGs, 64-bit Visibility Buffer, 16K Virtual Shadow Maps, hardware `RayQuery` / DXR 1.1 global illumination, and Play-in-Editor) in **Safe Rust** (`MIT OR Apache-2.0`) with ~8-second clean release builds and `< 1.1 MB` standalone executables.

## Concept Mapping

| Unreal Engine 5 | Monorok Engine |
|---|---|
| `UWorld` / `ULevel` (`.umap`) | `monorok_scene::Scene` + `SceneManager` (Git-diffable `.mrks` -> zero-parse `.mrk`) |
| `AActor` + `USceneComponent` hierarchy | `Entity` (`EntityView`) + `SceneNode` (`Parent` / `Children` 3D TRS cascade) |
| `UActorComponent` + `UPROPERTY()` reflection | `Component` + `ReflectionRegistry` (`ComponentMeta` / `FieldMeta`) |
| Blueprints / Gameplay C++ | Hot-reloadable typed **Luau** (`scripts/*.luau`) or native `monorok::Game` in Safe Rust |
| **Nanite** virtualized micropolygon geometry | `MeshletCluster` (`<= 64`v / `<= 124`t) + crack-free `MeshletLodDag` (`shaders/dag_lod_select.slang`) |
| **Lumen** Hardware Ray Tracing + Surface Cache | `VK_KHR_ray_query` / DXR 1.1 `BLAS`+`TLAS` + `WorldRadianceCache` + `RestirReservoir` + `SvgfDenoiser` |
| **Virtual Shadow Maps (VSM)** | `VirtualShadowMapCache` (`16K x 16K` virtual pages + dirty-sphere invalidation) |
| **TSR** (Temporal Super Resolution) | `FsrTemporalUpscaler` (`EASU` + 3x3 `YCoCg` variance clipping + `RCAS`) |
| **Material Editor** -> HLSL | `MaterialGraph` (`monorok-shader`) -> modular **Slang** -> SPIR-V 1.5 / DXIL / MSL |
| **Render Dependency Graph (RDG)** | `FrameGraph` (dead-pass culling, automatic transitions + UAV hazards, transient VRAM aliasing) |
| **Chaos Physics** | Deterministic 6-DOF `monorok-physics` (`Mat3` inertia, joints, `CharacterController`, spatial queries) |
| **MetaSounds** / Spatial Audio | `monorok-audio` (Woodworth spherical-head ITD delay panner, Butterworth occlusion, Hadamard FDN reverb) |
| **Unreal Editor** + Play-in-Editor (PIE) | `monorok-cli studio` (`StudioEditor` 3D gizmos, Undo/Redo, Inspector, `< 1 ms` PIE restore) |
