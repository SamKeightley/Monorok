# Migrating from Bevy + Bevy Solari + Avian to Monorok (`D-014`)

Monorok provides a familiar, idiomatic Rust workflow for developers coming from **Bevy**, **Bevy Solari**, and **Avian 3D**, while removing external crate-tree churn (`0` external Rust crates), keeping full LTO shipping binaries under `2.00 MiB` (`1,803.5 KiB (--profile release-dist)` in `v0.21.0`), and guaranteeing deterministic simulation (`DET-001`..`DET-004`).

**Prerequisites:** Rust `1.85+` and a local clone of the Monorok workspace (zero external crates to fetch).
**Verify:** Run `cargo run --release -p monorok-cli -- editor --headless` and `cargo test -p monorok-cli` — both exit `0` with deterministic verification output.

Scan any existing Bevy source directory to generate a file-by-file mapping checklist and starter `Plugin` scaffold (or inspect scenes visually with `monorok-cli editor` / `monorok-cli studio`):

```bash
cargo run --release -p monorok-cli -- migrate-bevy path/to/bevy_game/src path/to/monorok_port
```

## 1. ECS, Plugins, States, Resources & Events (`monorok-ecs`, `monorok`)

| Bevy (`0.15+`) | Monorok (`monorok::prelude::*`) |
| :--- | :--- |
| `App::new().add_plugins(...)` | `AppBuilder::new().add_plugin(&MyPlugin)` |
| `#[derive(Resource)]` + `Res<T>` / `ResMut<T>` | `world.insert_resource(val)` + `world.resource::<T>()` / `world.resource_mut::<T>()` |
| `EventWriter<E>` / `EventReader<E>` | `world.send_event(e)` / `world.read_events::<E>()` (double-buffered) |
| `#[derive(States)]` + `NextState<S>` | `app.init_state(S::Menu)` + `world.resource_mut::<State<S>>().set_next(S::Playing)` |
| `OnEnter(S)` / `OnExit(S)` / `in_state(S)` | `StateMachine::add_on_enter` / `add_on_exit` / `app.add_system_in_state(...)` |
| `Query<(&Transform, &Velocity)>` | `query_join_2(&world.transforms, &world.velocities)` or `world.query_custom_2::<A, B>()` |
| `Query<Entity, (With<Transform>, Without<Audio>)>` | `world.query_filtered(ArchetypeFilter::new().with(...).without(...))` |
| `ButtonInput<KeyCode>` / `ButtonInput<MouseButton>` | `RawInputState` (`key_just_pressed`, `wasd_or_arrows_2d`, `mouse_just_pressed`) |
| `Window` + `AppExit` + `AudioSink` | `world.resource_mut::<WindowHostControl>()` + `world.resource_mut::<AudioHostQueue>()` |
| `Gizmos` / `2d` shapes & `Sprite` / `Camera2d` | `app.canvas_2d` (`Canvas2D::with_camera(&Camera2D, ...)` + `tilemap_layer`, Pure-2D GPU fast-path) |
| `SceneRoot(asset_server.load("level.glb#Scene0"))` | `ctx.spawn_glb_scene_hierarchy(&glb_bytes, root_tr, base_id, Some(&mut scene))` |

## 2. Avian 3D Physics → `monorok-physics` (`PHY-004`..`PHY-016`)

| Avian 3D | Monorok (`monorok-physics`) |
| :--- | :--- |
| `PhysicsPlugins::default()` | `ctx.physics_mut()` / `ctx.spawn_pbr_rigid_body(...)` or `PhysicsSyncBridge::default()` |
| `RigidBody::{Dynamic, Static, Kinematic}` | `RigidBodyMode::{Dynamic, Static, Kinematic}` |
| `Collider::{cuboid, sphere, capsule, trimesh}` | `ColliderShape::{Box, Sphere, Capsule, Cylinder, ConvexHull, TriMesh, HeightField, Compound}` |
| `LinearVelocity` + `AngularVelocity` + `ComputedAngularInertia` | `Velocity`, `RigidBodyState` (`Mat3` principal inverse inertia tensor) |
| `CollisionLayers::new(memberships, filters)` | `CollisionLayers { memberships, filters }` |
| `Sensor` + `CollisionStarted` / `CollisionEnded` | `Sensor` + `world.read_events::<CollisionEvent>()` (`Started`, `Persisting`, `Ended`) |
| `SpatialQuery` (`cast_ray`, `cast_shape`, `aabb_intersections`) | `physics.cast_ray_filtered`, `cast_shape_filtered`, `point_intersections`, `aabb_intersections` |
| `FixedJoint` / `SphericalJoint` / `RevoluteJoint` / `PrismaticJoint` | `JointConstraint::{Fixed, Spherical, Revolute, Prismatic, SwingTwist}` |

## 3. Bevy Solari → `monorok-render` + Dual Vulkan 1.3 & DX12U RT (`REN-H02`..`REN-H06`)

| Bevy Solari | Monorok (`VulkanRenderer` & `Dx12Renderer`) |
| :--- | :--- |
| `SolariPlugin` + `RaytracingMesh3d` | `Engine::run_windowed` / `run_app_windowed` (`0` steady-state per-frame CPU or GPU allocations) |
| ReSTIR DI + ReSTIR GI | Clustered `ReSTIR DI` + Spatiotemporal `ReSTIR GI` + 5-cascade `65,536`-cell `SHARC` GI + Caustic Photons |
| Spatiotemporal denoiser | `ReBLUR` specular reprojection + Albedo-Demodulated Temporal-First `13×13` À-Trous Wavelet SVGF |
| `Camera3d` + `Bloom` + `DepthOfField` + `Tonemapping::AgX` | `SceneEnvironment` + `CameraRig3D` (256-bin GPU histogram auto-exposure, DoF, Motion Blur, `DisplayTonemap::AgxPunchy`, `ArtStyleMode`) |
