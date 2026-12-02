# Migrating from Unity to Monorok (`D-015`, `SCR-013`)

Monorok preserves the approachable `GameObject`, `Prefab`, and component Inspector mental model appreciated by **Unity** developers, provides **schema-generated C# P/Invoke / NativeAOT bindings** ([api/monorok_bindings.cs](../api/monorok_bindings.cs)), and replaces the URP/HDRP pipeline split with a single capability-resolved `Lite` → `Modern` → `HighEnd` renderer under a dual `MIT OR Apache-2.0` licence.

## Concept Mapping

| Unity | Monorok Engine (`v0.17.0`) |
| :--- | :--- |
| `GameObject` + `Transform` | `Entity` (`world.entity(e)` → `EntityView`) + `Transform` (`position`, `rotation`, `scale`) |
| `MonoBehaviour` (`Awake`, `FixedUpdate`, `Update`, `LateUpdate`) | `monorok::Game` trait (`setup`, `fixed_update`, `update`, `late_update` — `API-006`) |
| C# Gameplay Scripts | `api/monorok_bindings.cs` (`MonorokWorld`, `MonorokInput`, `MonorokPhysics`, `MonorokAudio`) + `CSharpNativeApiTable`, or typed Luau / Safe Rust |
| `.prefab` + Property Overrides | `monorok_scene::Prefab` + `PrefabPropertyOverride` keyed by persistent 128-bit `StableId` |
| `.unity` YAML Scene | Deterministic sorted-key `.mrks` text scene (cooked to zero-parse `.mrk` `SceneBinary`) |
| Input System (`InputActionAsset` / `Keyboard.current`) | `ActionMap` (`ActionContextId` layers) + `ctx.key_just_pressed(...)` / `ctx.wasd_or_arrows_2d()` + `InputBuffer` + `CoyoteTimer` |
| `Rigidbody` + `Collider` + `Physics.Raycast` | `monorok-physics` 6-DOF `PhysicsWorld` (`ctx.spawn_pbr_rigid_body`, `ctx.physics()`) + `physics.cast_ray_filtered` |
| `CinemachineVirtualCamera` | `CameraRig3D` (`Orbit`, `FreeFly`, `FirstPerson`, `ThirdPerson`, `RtsPanZoom`) + `Camera2D::smooth_follow` |
| `SpriteRenderer` / `Tilemap` / UI Toolkit | `Canvas2D` (`sprite`, `tilemap_layer`, SDF shapes/splines, MSDF `text`) + Flexbox `UiTree` |
| URP / HDRP | Unified `RenderTier::{Lite, Modern, HighEnd}` across Vulkan 1.3 & DirectX 12 Ultimate |
| AssetBundles / Addressables | Content-addressed `.mrk` containers + LZ4 `.mrkpak` archives + `AsyncWorldStreamingPipeline` |

## Calling Monorok from C# (`.NET 8+` / `NativeAOT`)

Bindings in [api/monorok_bindings.cs](../api/monorok_bindings.cs) are generated directly from [api/engine.schema.toml](../api/engine.schema.toml) via `monorok-cli verify-schemas .`:

```csharp
using Monorok;

Entity hero = MonorokWorld.Spawn(new Vec3(0f, 1.5f, -5f));
float moveX = MonorokInput.Axis(1) * 5.0f * dt;
MonorokWorld.Translate(hero, new Vec3(moveX, 0f, 0f));
```

Every `Entity` handle crossing the C# boundary carries a 32-bit `ENTITY_HANDLE_TAG` (`0x454E5459`) and non-zero generation counter validated inside Safe Rust (`CSharpHostBridge`), preventing dangling pointers or memory corruption.
