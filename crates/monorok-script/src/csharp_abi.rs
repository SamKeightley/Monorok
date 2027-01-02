//! 100% Safe Rust `extern "C"` C# / `NativeAOT` host ABI entrypoints (`SPEC.md SCR-013`, `D-015`)
//! matching every declaration in `api/monorok_bindings.cs` with zero `unsafe` code.

use std::cell::RefCell;

use monorok_core::{RawHandle, Vec3};
use monorok_ecs::{Velocity, World};
use monorok_input::DeterministicInputFrame;

use crate::host::{ScriptHost, UnavailableScriptHost};
use crate::{
    CSharpHostBridge, FfiEntity, FfiVec3, ScriptAnimParamEvent, ScriptCaptionEvent, ScriptRuntime,
    ScriptSfxEvent, ScriptVfxBurstEvent,
};

struct ActiveHostCtx {
    world: World,
    input: DeterministicInputFrame,
    host: Box<dyn ScriptHost>,
}

thread_local! {
    static ACTIVE_HOST_CTX: RefCell<Option<ActiveHostCtx>> = const { RefCell::new(None) };
}

fn split_host(ctx: &mut ActiveHostCtx) -> (&mut dyn ScriptHost, &mut World) {
    (&mut *ctx.host, &mut ctx.world)
}

struct HostRestoreGuard<'a> {
    world_slot: &'a mut World,
    prev_ctx: Option<ActiveHostCtx>,
}

impl Drop for HostRestoreGuard<'_> {
    fn drop(&mut self) {
        ACTIVE_HOST_CTX.with(|cell| {
            let prev = self.prev_ctx.take();
            if let Some(ctx) = std::mem::replace(&mut *cell.borrow_mut(), prev) {
                *self.world_slot = ctx.world;
            }
        });
    }
}

/// Binds `world` and `input` to the current thread for the duration of `f`, enabling C# /
/// `NativeAOT` delegates (`monorok_*`) to invoke the engine host safely without raw pointers.
pub fn with_csharp_host_context<R>(
    world: &mut World,
    input: &DeterministicInputFrame,
    f: impl FnOnce() -> R,
) -> R {
    with_csharp_script_host(world, input, Box::new(UnavailableScriptHost), f)
}

/// Like [`with_csharp_host_context`], but physics and navmesh entrypoints call `host`.
///
/// Re-entrant calls save and restore any outer host context cleanly rather than overwriting or
/// dropping the outer `World`.
pub fn with_csharp_script_host<R>(
    world: &mut World,
    input: &DeterministicInputFrame,
    host: Box<dyn ScriptHost>,
    f: impl FnOnce() -> R,
) -> R {
    let taken_world = std::mem::take(world);
    let prev_ctx = ACTIVE_HOST_CTX.with(|cell| {
        cell.borrow_mut().replace(ActiveHostCtx {
            world: taken_world,
            input: input.clone(),
            host,
        })
    });
    let _guard = HostRestoreGuard {
        world_slot: world,
        prev_ctx,
    };
    f()
}

/// Blittable `#[repr(C)]` vtable of all 18 `extern "C"` host functions matching `api/monorok_bindings.cs`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CSharpNativeApiTable {
    pub ai_find_path_next: extern "C" fn(FfiVec3, FfiVec3) -> FfiVec3,
    pub anim_set_param: extern "C" fn(FfiEntity, f32, f32) -> bool,
    pub audio_play_sfx: extern "C" fn(f32, f32) -> bool,
    pub audio_set_emitter: extern "C" fn(FfiEntity, f32, f32, f32) -> bool,
    pub input_axis: extern "C" fn(f32) -> f32,
    pub input_just_pressed: extern "C" fn(f32) -> bool,
    pub physics_cast_ray: extern "C" fn(FfiVec3, FfiVec3, f32) -> f32,
    pub physics_cast_sphere: extern "C" fn(FfiVec3, f32, FfiVec3, f32) -> f32,
    pub physics_apply_impulse: extern "C" fn(FfiEntity, FfiVec3) -> bool,
    pub physics_apply_torque_impulse: extern "C" fn(FfiEntity, FfiVec3) -> bool,
    pub ui_push_caption: extern "C" fn(f32, f32) -> bool,
    pub vfx_spawn_burst: extern "C" fn(FfiVec3, f32, f32) -> f32,
    pub world_spawn: extern "C" fn(FfiVec3) -> FfiEntity,
    pub world_despawn: extern "C" fn(FfiEntity) -> bool,
    pub world_position: extern "C" fn(FfiEntity) -> FfiVec3,
    pub world_translate: extern "C" fn(FfiEntity, FfiVec3) -> bool,
    pub world_set_velocity: extern "C" fn(FfiEntity, FfiVec3) -> bool,
    pub world_integrate_velocities_batch: extern "C" fn(f32) -> f32,
}

impl Default for CSharpNativeApiTable {
    fn default() -> Self {
        Self::canonical()
    }
}

impl CSharpNativeApiTable {
    #[must_use]
    pub const fn canonical() -> Self {
        Self {
            ai_find_path_next: monorok_ai_find_path_next,
            anim_set_param: monorok_anim_set_param,
            audio_play_sfx: monorok_audio_play_sfx,
            audio_set_emitter: monorok_audio_set_emitter,
            input_axis: monorok_input_axis,
            input_just_pressed: monorok_input_just_pressed,
            physics_cast_ray: monorok_physics_cast_ray,
            physics_cast_sphere: monorok_physics_cast_sphere,
            physics_apply_impulse: monorok_physics_apply_impulse,
            physics_apply_torque_impulse: monorok_physics_apply_torque_impulse,
            ui_push_caption: monorok_ui_push_caption,
            vfx_spawn_burst: monorok_vfx_spawn_burst,
            world_spawn: monorok_world_spawn,
            world_despawn: monorok_world_despawn,
            world_position: monorok_world_position,
            world_translate: monorok_world_translate,
            world_set_velocity: monorok_world_set_velocity,
            world_integrate_velocities_batch: monorok_world_integrate_velocities_batch,
        }
    }
}

#[must_use]
pub extern "C" fn monorok_audio_play_sfx(bus_id: f32, gain_db: f32) -> bool {
    ACTIVE_HOST_CTX.with(|cell| {
        let mut borrow = cell.borrow_mut();
        let Some(ctx) = borrow.as_mut() else {
            return false;
        };
        ctx.world.send_event(ScriptSfxEvent {
            bus_id: bus_id.clamp(0.0, f32::from(u16::MAX)) as u16,
            gain_db,
        });
        true
    })
}

#[must_use]
pub extern "C" fn monorok_input_axis(action_id: f32) -> f32 {
    ACTIVE_HOST_CTX.with(|cell| {
        let borrow = cell.borrow();
        let Some(ctx) = borrow.as_ref() else {
            return 0.0;
        };
        CSharpHostBridge::input_axis(&ctx.input, action_id.clamp(0.0, f32::from(u16::MAX)) as u16)
    })
}

#[must_use]
pub extern "C" fn monorok_input_just_pressed(action_id: f32) -> bool {
    ACTIVE_HOST_CTX.with(|cell| {
        let borrow = cell.borrow();
        let Some(ctx) = borrow.as_ref() else {
            return false;
        };
        CSharpHostBridge::input_just_pressed(
            &ctx.input,
            action_id.clamp(0.0, f32::from(u16::MAX)) as u16,
        )
    })
}

#[must_use]
pub extern "C" fn monorok_physics_cast_ray(
    origin: FfiVec3,
    direction: FfiVec3,
    max_distance: f32,
) -> f32 {
    ACTIVE_HOST_CTX.with(|cell| {
        let mut borrow = cell.borrow_mut();
        let Some(ctx) = borrow.as_mut() else {
            return -1.0;
        };
        let (host, world) = split_host(ctx);
        CSharpHostBridge::physics_cast_ray(host, world, origin, direction, max_distance)
    })
}

#[must_use]
pub extern "C" fn monorok_world_spawn(position: FfiVec3) -> FfiEntity {
    ACTIVE_HOST_CTX.with(|cell| {
        let mut borrow = cell.borrow_mut();
        let Some(ActiveHostCtx { world, .. }) = borrow.as_mut() else {
            return FfiEntity {
                packed: 0,
                type_tag: 0,
            };
        };
        CSharpHostBridge::world_spawn(world, position)
    })
}

#[must_use]
pub extern "C" fn monorok_world_despawn(entity: FfiEntity) -> bool {
    ACTIVE_HOST_CTX.with(|cell| {
        let mut borrow = cell.borrow_mut();
        let Some(ActiveHostCtx { world, .. }) = borrow.as_mut() else {
            return false;
        };
        CSharpHostBridge::world_despawn(world, entity).unwrap_or(false)
    })
}

#[must_use]
pub extern "C" fn monorok_world_position(entity: FfiEntity) -> FfiVec3 {
    ACTIVE_HOST_CTX.with(|cell| {
        let borrow = cell.borrow();
        let Some(ActiveHostCtx { world, .. }) = borrow.as_ref() else {
            return FfiVec3 {
                x: 0.0,
                y: 0.0,
                z: 0.0,
            };
        };
        let Ok(validated) = ScriptRuntime::validate_entity_handle(RawHandle {
            packed: entity.packed,
            type_tag: entity.type_tag,
        }) else {
            return FfiVec3 {
                x: 0.0,
                y: 0.0,
                z: 0.0,
            };
        };
        let p = world
            .transforms
            .get(validated)
            .map_or(Vec3::ZERO, |t| t.position);
        FfiVec3 {
            x: p.x,
            y: p.y,
            z: p.z,
        }
    })
}

#[must_use]
pub extern "C" fn monorok_world_translate(entity: FfiEntity, delta: FfiVec3) -> bool {
    ACTIVE_HOST_CTX.with(|cell| {
        let mut borrow = cell.borrow_mut();
        let Some(ActiveHostCtx { world, .. }) = borrow.as_mut() else {
            return false;
        };
        CSharpHostBridge::world_translate(world, entity, delta).unwrap_or(false)
    })
}

#[must_use]
pub extern "C" fn monorok_world_set_velocity(entity: FfiEntity, velocity: FfiVec3) -> bool {
    ACTIVE_HOST_CTX.with(|cell| {
        let mut borrow = cell.borrow_mut();
        let Some(ActiveHostCtx { world, .. }) = borrow.as_mut() else {
            return false;
        };
        let Ok(validated) = ScriptRuntime::validate_entity_handle(RawHandle {
            packed: entity.packed,
            type_tag: entity.type_tag,
        }) else {
            return false;
        };
        if !world.is_alive(validated) {
            return false;
        }
        let tick = world.tick;
        world.velocities.insert_tracked(
            validated,
            Velocity::from_linear(velocity.into_vec3()),
            tick,
        );
        true
    })
}

#[must_use]
pub extern "C" fn monorok_world_integrate_velocities_batch(dt: f32) -> f32 {
    ACTIVE_HOST_CTX.with(|cell| {
        let mut borrow = cell.borrow_mut();
        let Some(ActiveHostCtx { world, .. }) = borrow.as_mut() else {
            return 0.0;
        };
        CSharpHostBridge::world_integrate_velocities_batch(world, dt) as f32
    })
}

#[must_use]
pub extern "C" fn monorok_physics_cast_sphere(
    origin: FfiVec3,
    radius: f32,
    direction: FfiVec3,
    max_distance: f32,
) -> f32 {
    ACTIVE_HOST_CTX.with(|cell| {
        let mut borrow = cell.borrow_mut();
        let Some(ctx) = borrow.as_mut() else {
            return -1.0;
        };
        let (host, world) = split_host(ctx);
        match host.cast_sphere(
            world,
            origin.into_vec3(),
            radius,
            direction.into_vec3(),
            max_distance,
        ) {
            Ok(Some(dist)) => dist,
            Ok(None) | Err(_) => -1.0,
        }
    })
}

#[must_use]
pub extern "C" fn monorok_physics_apply_impulse(entity: FfiEntity, impulse: FfiVec3) -> bool {
    ACTIVE_HOST_CTX.with(|cell| {
        let mut borrow = cell.borrow_mut();
        let Some(ctx) = borrow.as_mut() else {
            return false;
        };
        let Ok(validated) = ScriptRuntime::validate_entity_handle(RawHandle {
            packed: entity.packed,
            type_tag: entity.type_tag,
        }) else {
            return false;
        };
        let (host, world) = split_host(ctx);
        host.apply_impulse(world, validated, impulse.into_vec3())
            .unwrap_or(false)
    })
}

#[must_use]
pub extern "C" fn monorok_physics_apply_torque_impulse(entity: FfiEntity, torque: FfiVec3) -> bool {
    ACTIVE_HOST_CTX.with(|cell| {
        let mut borrow = cell.borrow_mut();
        let Some(ctx) = borrow.as_mut() else {
            return false;
        };
        let Ok(validated) = ScriptRuntime::validate_entity_handle(RawHandle {
            packed: entity.packed,
            type_tag: entity.type_tag,
        }) else {
            return false;
        };
        let (host, world) = split_host(ctx);
        host.apply_torque_impulse(world, validated, torque.into_vec3())
            .unwrap_or(false)
    })
}

#[must_use]
pub extern "C" fn monorok_audio_set_emitter(
    entity: FfiEntity,
    bus_id: f32,
    gain_db: f32,
    max_distance: f32,
) -> bool {
    ACTIVE_HOST_CTX.with(|cell| {
        let mut borrow = cell.borrow_mut();
        let Some(ActiveHostCtx { world, .. }) = borrow.as_mut() else {
            return false;
        };
        let Ok(validated) = ScriptRuntime::validate_entity_handle(RawHandle {
            packed: entity.packed,
            type_tag: entity.type_tag,
        }) else {
            return false;
        };
        crate::vm::set_entity_audio_emitter(
            world,
            validated,
            bus_id.clamp(0.0, f32::from(u16::MAX)) as u16,
            gain_db,
            max_distance,
        )
    })
}

#[must_use]
pub extern "C" fn monorok_anim_set_param(entity: FfiEntity, param_id: f32, value: f32) -> bool {
    ACTIVE_HOST_CTX.with(|cell| {
        let mut borrow = cell.borrow_mut();
        let Some(ActiveHostCtx { world, .. }) = borrow.as_mut() else {
            return false;
        };
        let Ok(validated) = ScriptRuntime::validate_entity_handle(RawHandle {
            packed: entity.packed,
            type_tag: entity.type_tag,
        }) else {
            return false;
        };
        if !world.is_alive(validated) {
            return false;
        }
        world.send_event(ScriptAnimParamEvent {
            entity: validated,
            param_id: param_id.clamp(0.0, f32::from(u16::MAX)) as u16,
            value,
        });
        true
    })
}

#[must_use]
pub extern "C" fn monorok_vfx_spawn_burst(position: FfiVec3, count: f32, speed: f32) -> f32 {
    ACTIVE_HOST_CTX.with(|cell| {
        let mut borrow = cell.borrow_mut();
        let Some(ActiveHostCtx { world, .. }) = borrow.as_mut() else {
            return 0.0;
        };
        let c = count.max(0.0) as u32;
        world.send_event(ScriptVfxBurstEvent {
            position: position.into_vec3(),
            count: c,
            speed: speed.max(0.0),
        });
        c as f32
    })
}

#[must_use]
pub extern "C" fn monorok_ai_find_path_next(start: FfiVec3, goal: FfiVec3) -> FfiVec3 {
    ACTIVE_HOST_CTX.with(|cell| {
        let mut borrow = cell.borrow_mut();
        let Some(ctx) = borrow.as_mut() else {
            return goal;
        };
        let (host, world) = split_host(ctx);
        match host.find_path_next(world, start.into_vec3(), goal.into_vec3()) {
            Ok(next) => FfiVec3 {
                x: next.x,
                y: next.y,
                z: next.z,
            },
            Err(_) => goal,
        }
    })
}

#[must_use]
pub extern "C" fn monorok_ui_push_caption(speaker_id: f32, duration: f32) -> bool {
    ACTIVE_HOST_CTX.with(|cell| {
        let mut borrow = cell.borrow_mut();
        let Some(ActiveHostCtx { world, .. }) = borrow.as_mut() else {
            return false;
        };
        world.send_event(ScriptCaptionEvent {
            speaker_id: speaker_id.clamp(0.0, f32::from(u16::MAX)) as u16,
            duration_sec: duration,
        });
        true
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use monorok_input::{ActionId, ActionKind, ActionMap, InputSource, KeyCode, RawInputState};

    #[test]
    fn csharp_extern_c_abi_table_executes_all_10_schema_entrypoints_safely() {
        use crate::host::TestScriptHost;

        let mut world = World::new();
        let host = Box::new(TestScriptHost {
            ray: Some(4.5),
            sphere: Some(2.5),
            waypoint: Vec3::new(1.0, 0.0, 1.0),
            ..TestScriptHost::default()
        });
        let mut map = ActionMap::new();
        map.register_action(ActionId(1), "MoveX", ActionKind::Axis, 0.1);
        map.bind(ActionId(1), InputSource::Key(KeyCode::KeyD), 1.0);
        let mut raw = RawInputState::new();
        raw.press_key(KeyCode::KeyD);
        let input = map.sample_frame_stateful(&raw, 1);

        let api = CSharpNativeApiTable::canonical();
        with_csharp_script_host(&mut world, &input, host, || {
            let e = (api.world_spawn)(FfiVec3 {
                x: 1.0,
                y: 2.0,
                z: -5.0,
            });
            assert!((api.input_just_pressed)(1.0));
            let ax = (api.input_axis)(1.0);
            assert!((ax - 1.0).abs() < 1e-5);
            assert!((api.world_translate)(
                e,
                FfiVec3 {
                    x: ax * 2.0,
                    y: 0.0,
                    z: 0.0,
                }
            ));
            assert!((api.world_set_velocity)(
                e,
                FfiVec3 {
                    x: 0.0,
                    y: 4.0,
                    z: 0.0,
                }
            ));
            assert!(((api.world_integrate_velocities_batch)(0.5) - 1.0).abs() < 1e-5);
            let pos = (api.world_position)(e);
            assert!((pos.x - 3.0).abs() < 1e-4 && (pos.y - 4.0).abs() < 1e-4);
            let hit = (api.physics_cast_ray)(
                FfiVec3 {
                    x: 3.0,
                    y: 4.0,
                    z: 0.0,
                },
                FfiVec3 {
                    x: 0.0,
                    y: 0.0,
                    z: -1.0,
                },
                20.0,
            );
            assert!(hit > 3.5 && hit < 5.5);
            let sweep = (api.physics_cast_sphere)(
                FfiVec3 {
                    x: 0.0,
                    y: 0.0,
                    z: 0.0,
                },
                0.5,
                FfiVec3 {
                    x: 1.0,
                    y: 0.0,
                    z: 0.0,
                },
                8.0,
            );
            assert!((sweep - 2.5).abs() < 1e-4);
            assert!((api.physics_apply_impulse)(
                e,
                FfiVec3 {
                    x: 1.0,
                    y: 0.0,
                    z: 0.0,
                }
            ));
            let wp = (api.ai_find_path_next)(
                FfiVec3 {
                    x: -2.0,
                    y: 0.0,
                    z: -2.0,
                },
                FfiVec3 {
                    x: 2.0,
                    y: 0.0,
                    z: 2.0,
                },
            );
            assert!((wp.x - 1.0).abs() < 1e-4);
            assert!((api.audio_play_sfx)(2.0, -3.0));
            assert!((api.world_despawn)(e));
        });

        assert_eq!(world.entity_count(), 0);
        assert_eq!(world.read_events::<ScriptSfxEvent>().len(), 1);
    }
}
