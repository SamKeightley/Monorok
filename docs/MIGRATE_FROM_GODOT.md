# Migrating from Godot 4 to Monorok (`D-015`)

Monorok keeps everything developers appreciate about lightweight workflows—sub-second startup, a single ~1 MB self-contained executable, human-readable Git-friendly text scenes, and fast dynamically-typed scripting—while adding deterministic simulation and a visibility-buffer / hardware ray-traced 3D renderer built in `#![forbid(unsafe_code)]` Safe Rust.

## Concept Mapping

| Godot 4 | Monorok Engine |
|---|---|
| `.tscn` text scene | `.mrks` deterministic sorted-key text scene (`serialize_scene_to_mrks` / `deserialize_scene_from_mrks`) |
| `PackedScene` (`instantiate()`) | `Prefab` (`scene.instantiate_prefab(...)` with `PrefabPropertyOverride`) |
| `Node3D` hierarchy | `SceneNode` (`add_child_node`, `reparent_node`, breadth-first TRS propagation) + ECS `Parent`/`Children` |
| `GDScript` (`.gd`) | Gradual-typed **Luau** (`scripts/*.luau` + strict LSP types in `api/monorok.d.luau` + `< 1 ms` hot reload) |
| `GDExtension` (C++ / Rust) | First-class `monorok::Game` & `Plugin` traits in Safe Rust with direct zero-FFI access to every crate |
| `CharacterBody3D::move_and_slide` | `monorok_physics::CharacterVirtual::extended_update` / `CharacterController::move_and_slide` + `CoyoteTimer` |
| `RigidBody3D` + `Area3D` + `RayCast3D` | `PhysicsWorld` (`ctx.spawn_pbr_rigid_body`) + `Sensor` (`CollisionEvent`) + `physics.cast_ray` / `SpatialQuery` |
| `Node2D::_draw` + `Camera2D` + `TileMapLayer` | `ctx.canvas_2d` (`Canvas2D::with_camera(&Camera2D, ...)` + `tilemap_layer`, Pure-2D GPU fast-path) |
| `InputMap` (`Input.get_vector`, `is_action_just_pressed`) | `ctx.wasd_or_arrows_2d()`, `ctx.key_just_pressed(...)`, `ActionMap` (`ctx.axis`, `ctx.just_pressed`) |
| `Control` containers (`HBoxContainer`, `VBoxContainer`, `NinePatchRect`) | `UiTree` (`FlexDirection::{Row, Column}`, `expand_nine_slice_sprites`, 3-channel `MsdfGlyphAtlas`, `AccessKit` roles) |
| `.pck` export pack | LZ4-compressed `.mrkpak` archive (`monorok-cli cook` + `monorok-cli package`) |

## GDScript vs Monorok Luau Example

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
