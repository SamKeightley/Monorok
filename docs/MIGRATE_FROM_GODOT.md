# Migrating from Godot 4 to Monorok (`D-015`)

Monorok embraces the qualities developers value most in **Godot 4**—instant startup, a compact `< 2.00 MiB` (`1,803.5 KiB (--profile release-dist)`) self-contained executable, human-readable Git-friendly text scenes, and sub-millisecond scripted iteration—while adding bit-exact simulation determinism, rollback networking, and a GPU-driven visibility-buffer & hardware ray-traced 3D renderer in `#![forbid(unsafe_code)]` Safe Rust.

**Prerequisites:** Rust `1.85+` and a local clone of the Monorok workspace (optional `slangc` for shader recompilation).
**Verify:** Run `cargo run --release -p monorok-cli -- editor --headless` and `cargo run --release -p monorok-cli -- verify-schemas .` — expect a clean exit with `10` headless ticks verified.

## Concept Mapping

| Godot 4 | Monorok Engine (`v0.21.0`) |
| :--- | :--- |
| `.tscn` text scene | `.mrks` deterministic sorted-key text scene (`serialize_scene_to_mrks` / `deserialize_scene_from_mrks`) |
| `PackedScene` (`instantiate()`) | `Prefab` (`instantiate_prefab_with_overrides` keyed by 128-bit `StableId`) |
| `Node3D` hierarchy | `SceneNode` & ECS `LocalTransform` + `Parent` (`HierarchyPropagateSystem`, `0` steady-state allocs) |
| `GDScript` (`.gd`) | Gradual-typed **Luau** (`scripts/*.luau` + strict IDE types in [api/monorok.d.luau](../api/monorok.d.luau) + `< 1 ms` hot reload) |
| `GDExtension` (C++ / Rust) | First-class `monorok::Game` & `Plugin` traits in Safe Rust with direct zero-FFI access to every engine crate |
| `CharacterBody3D::move_and_slide` | `monorok_physics::CharacterVirtual::extended_update` / `CharacterController::move_and_slide` + `CoyoteTimer` |
| `RigidBody3D` + `Area3D` + `RayCast3D` | `PhysicsWorld` (`ctx.spawn_pbr_rigid_body`) + `Sensor` (`CollisionEvent`) + `physics.cast_ray_filtered` |
| `Node2D::_draw` + `Camera2D` + `TileMapLayer` | `ctx.canvas_2d` (`Canvas2D::with_camera(&Camera2D, ...)` + `tilemap_layer`, Pure-2D GPU fast-path) |
| `InputMap` (`Input.get_vector`, `is_action_just_pressed`) | `ctx.wasd_or_arrows_2d()`, `ctx.key_just_pressed(...)`, `ActionMap` (`ctx.axis`, `ctx.just_pressed`) |
| `Control` (`HBoxContainer`, `VBoxContainer`, `NinePatchRect`) | `UiTree` (`FlexDirection::{Row, Column}`, `expand_nine_slice_sprites`, UTF-8 `DynamicMsdfFontAtlas`, `AccessKit` roles) & `monorok-ui::immediate` |
| Godot Editor (`F5` Run Scene) | `monorok-cli editor` (immediate-mode Creator Studio with `< 0.3 ms` `F5` PIE) & `monorok-cli studio` (`.mrks` scene studio) |
| `.pck` export pack | LZ4-compressed `.mrkpak` archive (`monorok-cli cook` + `monorok-cli package`) |

## GDScript vs. Monorok Typed Luau

```lua
-- scripts/main.luau (hot-reloads in < 1 ms while preserving `state.*`)
function on_setup()
    state.hero = world.spawn(vec3(0.0, 1.0, -5.0))
end

function on_fixed_update(dt: number)
    local dx: number = input.axis(1) * 6.0 * dt
    world.translate(state.hero, vec3(dx, 0.0, 0.0))
    if input.just_pressed(3) then
        audio.play_sfx(1, -3.0)
    end
end
```
