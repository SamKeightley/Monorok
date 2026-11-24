# Migrating from Bevy + Bevy Solari + Avian to Monorok (`D-014`)

Monorok is engineered as a direct, zero-bloat replacement for **Bevy**, **Bevy Solari**, and **Avian 3D** with deterministic execution (`DET-001`..`DET-004`), `< 1.1 MB` release binaries (`BUD-001`), and zero third-party crate churn.

Run the automated scanner on any existing Bevy project to generate a file-by-file mapping checklist and plugin stub:

```bash
cargo run -p monorok-cli -- migrate-bevy path/to/bevy_game/src path/to/monorok_port
```

## 1. ECS, Plugins, States, Resources & Events (`monorok-ecs`, `monorok`)

| Bevy (`0.15+`) | Monorok (`monorok::prelude::*`) |
|---|---|
| `App::new().add_plugins(...)` | `AppBuilder::new().add_plugin(&MyPlugin)` |
| `#[derive(Resource)]` + `Res<T>` / `ResMut<T>` | `world.insert_resource(val)` + `world.resource::<T>()` / `world.resource_mut::<T>()` |
| `EventWriter<E>` / `EventReader<E>` | `world.send_event(e)` / `world.read_events::<E>()` (double-buffered) |
| `#[derive(States)]` + `NextState<S>` | `app.init_state(S::Menu)` + `world.resource_mut::<State<S>>().set_next(S::Playing)` |
| `OnEnter(S)` / `OnExit(S)` / `in_state(S)` | `StateMachine::add_on_enter` / `add_on_exit` / `app.add_system_in_state(...)` |
| `Query<(&Transform, &Velocity)>` | `query_join_2(&world.transforms, &world.velocities)` or `world.query_custom_2::<A, B>()` |
| `Query<Entity, (With<Transform>, Without<Audio>)>` | `world.query_filtered(ArchetypeFilter::new().with(...).without(...))` |
| `SceneRoot(asset_server.load("level.glb#Scene0"))` | `ctx.spawn_glb_scene_hierarchy(&glb_bytes, root_tr, base_id, Some(&mut scene))` |

## 2. Avian 3D Physics -> `monorok-physics` (`PHY-004`..`PHY-007`)

| Avian 3D | Monorok (`monorok-physics`) |
|---|---|
| `PhysicsPlugins::default()` | `app.add_system(ScheduleStage::FixedUpdate, PhysicsSyncBridge::default())` |
| `RigidBody::{Dynamic, Static, Kinematic}` | `RigidBodyMode::{Dynamic, Static, Kinematic}` |
| `Collider::{cuboid, sphere, capsule, trimesh}` | `ColliderShape::{Box, Sphere, Capsule, TriangleMesh}` |
| `LinearVelocity` + `AngularVelocity` + `ComputedAngularInertia` | `Velocity`, `AngularVelocity3D`, `RigidBody6Dof` (`Mat3` principal inertia tensor) |
| `CollisionLayers::new(memberships, filters)` | `CollisionLayers { memberships, filters }` |
| `Sensor` + `CollisionStarted` / `CollisionEnded` | `Sensor` + `world.read_events::<CollisionEvent>()` (`Started`, `Persisting`, `Ended`) |
| `SpatialQuery` (`cast_ray`, `cast_shape`, `aabb_intersections`) | `jolt.cast_ray_filtered`, `cast_shape_filtered`, `point_intersections`, `aabb_intersections` |
| `FixedJoint` / `SphericalJoint` / `RevoluteJoint` / `PrismaticJoint` | `JointConstraint::{Fixed, Spherical, Revolute, Prismatic}` |

## 3. Bevy Solari -> `monorok-render` + Hardware RT (`REN-H02`..`REN-H06`)

| Bevy Solari | Monorok (`monorok-render` + `monorok-rhi-vk` / `monorok-rhi-dx12`) |
|---|---|
| `SolariPlugin` + `RaytracingMesh3d` | `RenderTier::HighEnd` + `GpuRtMeshAsset` per-mesh `BLAS` / multi-instance `TLAS` |
| ReSTIR DI + ReSTIR GI | `RestirReservoir` + `WorldRadianceCache` + `shaders/restir_di_gi.slang` |
| Spatiotemporal denoiser | `SvgfDenoiser` (`accumulate_temporal` + 5x5 edge-stopping `atrous_wavelet_pass`) |
| `Camera3d` + `Bloom` + `DepthOfField` + `Tonemapping::AgX` | `PostProcessStack` (Dual-Kawase HDR Bloom, thin-lens CoC Bokeh DoF, AgX, `16x16x16` 3D LUT) |
