# Monorok Script API Reference (v2.0.0)

- `world.spawn`(`position: Vec3`) -> `Entity`: Spawns a new entity at the given position.
- `world.despawn`(`entity: Entity`) -> `boolean`: Removes an alive entity safely from the world.
- `world.position`(`entity: Entity`) -> `Vec3`: Reads the world-space position of an alive entity.
- `world.translate`(`entity: Entity, delta: Vec3`) -> `boolean`: Translates an alive entity's position by delta.
- `world.set_velocity`(`entity: Entity, velocity: Vec3`) -> `boolean`: Assigns linear 3D velocity to an alive entity.
- `world.integrate_velocities_batch`(`dt: number`) -> `number` *(bulk Rust path)*: Bulk Rust loop integrating velocities across all dynamic entities.
- `input.axis`(`action_id: number`) -> `number`: Reads the deterministic quantized axis value in [-1.0, 1.0].
- `input.just_pressed`(`action_id: number`) -> `boolean`: Returns true only on the tick an action transitions to pressed.
- `physics.cast_ray`(`origin: Vec3, direction: Vec3, max_distance: number`) -> `number?`: Casts a 3D ray against world colliders and returns hit distance or nil.
- `physics.cast_sphere`(`origin: Vec3, radius: number, direction: Vec3, max_distance: number`) -> `number?`: Sweeps a sphere collider along direction and returns time-of-impact distance or nil.
- `physics.apply_impulse`(`entity: Entity, impulse: Vec3`) -> `boolean`: Applies an instantaneous 3D linear impulse to an alive entity.
- `physics.apply_torque_impulse`(`entity: Entity, torque: Vec3`) -> `boolean`: Applies an instantaneous 3D angular torque impulse to an alive entity.
- `audio.play_sfx`(`bus_id: number, gain_db: number`) -> `boolean`: Enqueues a spatial or UI sound effect trigger on the target mixer bus.
- `audio.set_emitter`(`entity: Entity, bus_id: number, gain_db: number, max_distance: number`) -> `boolean`: Configures or attaches a 3D spatial AudioEmitter component on an alive entity.
- `anim.set_param`(`entity: Entity, param_id: number, value: number`) -> `boolean`: Updates a float parameter on an entity's AnimStateMachine.
- `vfx.spawn_burst`(`position: Vec3, count: number, speed: number`) -> `number`: Emits a deterministic GPU/CPU VFX particle burst event at position.
- `ai.find_path_next`(`start: Vec3, goal: Vec3`) -> `Vec3`: Queries the world NavMesh for the next string-pulled 3D waypoint from start toward goal.
- `ui.push_caption`(`speaker_id: number, duration: number`) -> `boolean`: Pushes a timed closed-caption event into the HUD accessibility queue.
