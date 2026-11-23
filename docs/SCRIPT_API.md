# Monorok Script API Reference (v1.0.0)

- `world.spawn`(`position: Vec3`) -> `Entity`: Spawns a new entity at the given position.
- `world.despawn`(`entity: Entity`) -> `boolean`: Removes an alive entity safely from the world.
- `world.position`(`entity: Entity`) -> `Vec3`: Reads the world-space position of an alive entity.
- `world.translate`(`entity: Entity, delta: Vec3`) -> `boolean`: Translates an alive entity's position by delta.
- `world.set_velocity`(`entity: Entity, velocity: Vec3`) -> `boolean`: Assigns linear 3D velocity to an alive entity.
- `world.integrate_velocities_batch`(`dt: number`) -> `number` *(bulk Rust path)*: Bulk Rust loop integrating velocities across all dynamic entities.
- `input.axis`(`action_id: number`) -> `number`: Reads the deterministic quantized axis value in [-1.0, 1.0].
- `input.just_pressed`(`action_id: number`) -> `boolean`: Returns true only on the tick an action transitions to pressed.
- `physics.cast_ray`(`origin: Vec3, direction: Vec3, max_distance: number`) -> `number?`: Casts a 3D ray against world colliders and returns hit distance or nil.
- `audio.play_sfx`(`bus_id: number, gain_db: number`) -> `boolean`: Enqueues a spatial or UI sound effect trigger on the target mixer bus.
