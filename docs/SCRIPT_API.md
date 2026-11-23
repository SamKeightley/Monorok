# Monorok Script API Reference (v0.2.0)

- `world.spawn`(`position: Vec3`) -> `Entity`: Spawns a new entity at the given position.
- `world.despawn`(`entity: Entity`) -> `boolean`: Queues an entity for safe removal at the next sync point.
- `world.translate`(`entity: Entity, delta: Vec3`) -> `boolean`: Translates an alive entity's position by delta.
- `world.integrate_velocities_batch`(`dt: number`) -> `number` *(bulk Rust path)*: Bulk Rust loop integrating velocities across all dynamic entities.
- `input.axis`(`action_id: number`) -> `number`: Reads the deterministic quantized axis value in [-1.0, 1.0].
- `input.just_pressed`(`action_id: number`) -> `boolean`: Returns true only on the tick an action transitions to pressed.
