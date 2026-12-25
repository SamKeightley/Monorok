//! Shared host-builtin dispatch for both the register-bytecode and AST Luau VMs (`SCR-002`).

use monorok_core::Vec3;
use monorok_ecs::{AudioEmitter, Entity, Transform, Velocity, World};
use monorok_input::{ActionId, DeterministicInputFrame};

use crate::bytecode::HostBuiltinId;
use crate::host::ScriptHost;
use crate::vm::{make_err, LuauValue};
use crate::{
    SandboxPolicy, ScriptAnimParamEvent, ScriptCaptionEvent, ScriptError, ScriptRuntime,
    ScriptSfxEvent, ScriptVfxBurstEvent,
};

/// Capability required by a host builtin. `None` means the builtin is in-engine and not a
/// filesystem, network, or OS-environment call. A new host builtin must name its capability here.
fn host_builtin_capability(builtin: HostBuiltinId) -> Option<&'static str> {
    match builtin {
        HostBuiltinId::Tostring
        | HostBuiltinId::Vec3New
        | HostBuiltinId::WorldSpawn
        | HostBuiltinId::WorldDespawn
        | HostBuiltinId::WorldPosition
        | HostBuiltinId::WorldTranslate
        | HostBuiltinId::WorldSetVelocity
        | HostBuiltinId::WorldIntegrateVelocitiesBatch
        | HostBuiltinId::InputAxis
        | HostBuiltinId::InputJustPressed
        | HostBuiltinId::PhysicsCastRay
        | HostBuiltinId::PhysicsCastSphere
        | HostBuiltinId::PhysicsApplyImpulse
        | HostBuiltinId::PhysicsApplyTorqueImpulse
        | HostBuiltinId::AudioPlaySfx
        | HostBuiltinId::AudioSetEmitter
        | HostBuiltinId::AnimSetParam
        | HostBuiltinId::VfxSpawnBurst
        | HostBuiltinId::AiFindPathNext
        | HostBuiltinId::UiPushCaption => None,
    }
}

/// Runs the sandbox check that every host dispatch path must pass before a side effect.
///
/// # Errors
/// Returns [`ScriptError`] when `builtin` names a capability this sandbox denies.
pub(crate) fn reject_blocked_capability(
    sandbox: SandboxPolicy,
    builtin: HostBuiltinId,
    file: &str,
    line: u32,
) -> Result<(), ScriptError> {
    if let Some(capability) = host_builtin_capability(builtin) {
        if !sandbox.host_capability_allowed(capability) {
            return Err(make_err(
                file,
                line,
                format!(
                    "sandbox blocked unauthorized access to '{capability}'; grant permission in SandboxPolicy if intended"
                ),
            ));
        }
    }
    Ok(())
}

/// Executes a pre-resolved [`HostBuiltinId`] identically for both register-bytecode and AST VMs.
#[inline]
pub(crate) fn invoke_host_builtin(
    builtin: HostBuiltinId,
    file: &str,
    line: u32,
    args: &[LuauValue],
    world: &mut World,
    input: &DeterministicInputFrame,
    host: &mut dyn ScriptHost,
) -> Result<LuauValue, ScriptError> {
    let first = args.first().unwrap_or(&LuauValue::Nil);
    match builtin {
        HostBuiltinId::Tostring => Ok(LuauValue::Str(first.display_string())),
        HostBuiltinId::Vec3New => builtin_vec3_new(file, line, args),
        HostBuiltinId::WorldSpawn => builtin_world_spawn(file, line, first, world),
        HostBuiltinId::WorldDespawn => builtin_world_despawn(file, line, first, world),
        HostBuiltinId::WorldPosition => builtin_world_position(file, line, first, world),
        HostBuiltinId::WorldTranslate => builtin_world_translate(file, line, args, world),
        HostBuiltinId::WorldSetVelocity => builtin_world_set_velocity(file, line, args, world),
        HostBuiltinId::WorldIntegrateVelocitiesBatch => {
            builtin_world_integrate_velocities(file, line, first, world)
        }
        HostBuiltinId::InputAxis => Ok(LuauValue::Number(f64::from(
            input.axis_f32(ActionId(first.as_f32(file, line)? as u16)),
        ))),
        HostBuiltinId::InputJustPressed => Ok(LuauValue::Bool(
            input.just_pressed(ActionId(first.as_f32(file, line)? as u16)),
        )),
        HostBuiltinId::PhysicsCastRay => builtin_physics_cast_ray(file, line, args, world, host),
        HostBuiltinId::PhysicsCastSphere => {
            builtin_physics_cast_sphere(file, line, args, world, host)
        }
        HostBuiltinId::PhysicsApplyImpulse => {
            builtin_physics_apply_impulse(file, line, args, world, host)
        }
        HostBuiltinId::PhysicsApplyTorqueImpulse => {
            builtin_physics_apply_torque(file, line, args, world, host)
        }
        HostBuiltinId::AudioPlaySfx => builtin_audio_play_sfx(file, line, args, world),
        HostBuiltinId::AudioSetEmitter => builtin_audio_set_emitter(file, line, args, world),
        HostBuiltinId::AnimSetParam => builtin_anim_set_param(file, line, args, world),
        HostBuiltinId::VfxSpawnBurst => builtin_vfx_spawn_burst(file, line, args, world),
        HostBuiltinId::AiFindPathNext => builtin_ai_find_path_next(file, line, args, world, host),
        HostBuiltinId::UiPushCaption => builtin_ui_push_caption(file, line, args, world),
    }
}

fn validate_entity_arg(val: &LuauValue, file: &str, line: u32) -> Result<Entity, ScriptError> {
    ScriptRuntime::validate_entity_handle(val.as_handle(file, line)?)
        .map_err(|err| make_err(file, line, err.to_string()))
}

fn stamp_host_error(file: &str, line: u32, err: ScriptError) -> ScriptError {
    if err.file.is_empty() {
        make_err(file, line, err.message)
    } else {
        err
    }
}

fn map_host_hit(
    file: &str,
    line: u32,
    res: Result<Option<f32>, ScriptError>,
) -> Result<LuauValue, ScriptError> {
    match res {
        Ok(Some(dist)) => Ok(LuauValue::Number(f64::from(dist))),
        Ok(None) => Ok(LuauValue::Nil),
        Err(err) => Err(stamp_host_error(file, line, err)),
    }
}

fn builtin_vec3_new(file: &str, line: u32, args: &[LuauValue]) -> Result<LuauValue, ScriptError> {
    if args.len() != 3 {
        return Err(make_err(file, line, "vec3(x, y, z) requires 3 arguments"));
    }
    Ok(LuauValue::Vec3(Vec3::new(
        args[0].as_f32(file, line)?,
        args[1].as_f32(file, line)?,
        args[2].as_f32(file, line)?,
    )))
}

fn builtin_world_spawn(
    file: &str,
    line: u32,
    first: &LuauValue,
    world: &mut World,
) -> Result<LuauValue, ScriptError> {
    let pos = first.as_vec3(file, line)?;
    let entity = world.spawn();
    world
        .transforms
        .insert_tracked(entity, Transform::from_position(pos), world.tick);
    Ok(LuauValue::Entity(ScriptRuntime::wrap_entity(entity)))
}

fn builtin_world_despawn(
    file: &str,
    line: u32,
    first: &LuauValue,
    world: &mut World,
) -> Result<LuauValue, ScriptError> {
    let entity = validate_entity_arg(first, file, line)?;
    Ok(LuauValue::Bool(world.despawn(entity)))
}

fn builtin_world_position(
    file: &str,
    line: u32,
    first: &LuauValue,
    world: &World,
) -> Result<LuauValue, ScriptError> {
    let entity = validate_entity_arg(first, file, line)?;
    world
        .transforms
        .get(entity)
        .map(|t| LuauValue::Vec3(t.position))
        .ok_or_else(|| make_err(file, line, "stale or transform-less entity handle"))
}

fn builtin_world_translate(
    file: &str,
    line: u32,
    args: &[LuauValue],
    world: &mut World,
) -> Result<LuauValue, ScriptError> {
    if args.len() != 2 {
        return Err(make_err(
            file,
            line,
            "world.translate(entity, delta) requires 2 arguments",
        ));
    }
    let entity = validate_entity_arg(&args[0], file, line)?;
    let delta = args[1].as_vec3(file, line)?;
    if let Some(tr) = world.transforms.get_mut_tracked(entity, world.tick) {
        tr.position += delta;
        Ok(LuauValue::Bool(true))
    } else {
        Err(make_err(file, line, "cannot translate destroyed entity"))
    }
}

fn builtin_world_set_velocity(
    file: &str,
    line: u32,
    args: &[LuauValue],
    world: &mut World,
) -> Result<LuauValue, ScriptError> {
    if args.len() != 2 {
        return Err(make_err(
            file,
            line,
            "world.set_velocity(entity, vel) requires 2 arguments",
        ));
    }
    let entity = validate_entity_arg(&args[0], file, line)?;
    let vel = args[1].as_vec3(file, line)?;
    if !world.is_alive(entity) {
        return Ok(LuauValue::Bool(false));
    }
    world
        .velocities
        .insert_tracked(entity, Velocity::from_linear(vel), world.tick);
    Ok(LuauValue::Bool(true))
}

fn builtin_world_integrate_velocities(
    file: &str,
    line: u32,
    first: &LuauValue,
    world: &mut World,
) -> Result<LuauValue, ScriptError> {
    let dt = first.as_f32(file, line)?;
    let tick = world.tick;
    let mut count = 0u32;
    for (entity, vel) in world.velocities.iter() {
        if let Some(tr) = world.transforms.get_mut_tracked(entity, tick) {
            tr.position += vel.linear * dt;
            count += 1;
        }
    }
    Ok(LuauValue::Number(f64::from(count)))
}

fn builtin_physics_cast_ray(
    file: &str,
    line: u32,
    args: &[LuauValue],
    world: &World,
    host: &mut dyn ScriptHost,
) -> Result<LuauValue, ScriptError> {
    if args.len() != 3 {
        return Err(make_err(
            file,
            line,
            "physics.cast_ray(origin, dir, max_dist) requires 3 arguments",
        ));
    }
    let origin = args[0].as_vec3(file, line)?;
    let direction = args[1].as_vec3(file, line)?;
    let max_distance = args[2].as_f32(file, line)?;
    map_host_hit(
        file,
        line,
        host.cast_ray(world, origin, direction, max_distance),
    )
}

fn builtin_physics_cast_sphere(
    file: &str,
    line: u32,
    args: &[LuauValue],
    world: &World,
    host: &mut dyn ScriptHost,
) -> Result<LuauValue, ScriptError> {
    if args.len() != 4 {
        return Err(make_err(
            file,
            line,
            "physics.cast_sphere(origin, radius, dir, max_dist) requires 4 arguments",
        ));
    }
    let origin = args[0].as_vec3(file, line)?;
    let radius = args[1].as_f32(file, line)?;
    let direction = args[2].as_vec3(file, line)?;
    let max_distance = args[3].as_f32(file, line)?;
    map_host_hit(
        file,
        line,
        host.cast_sphere(world, origin, radius, direction, max_distance),
    )
}

fn builtin_physics_apply_impulse(
    file: &str,
    line: u32,
    args: &[LuauValue],
    world: &mut World,
    host: &mut dyn ScriptHost,
) -> Result<LuauValue, ScriptError> {
    if args.len() != 2 {
        return Err(make_err(
            file,
            line,
            "physics.apply_impulse(entity, impulse) requires 2 arguments",
        ));
    }
    let entity = validate_entity_arg(&args[0], file, line)?;
    let impulse = args[1].as_vec3(file, line)?;
    host.apply_impulse(world, entity, impulse)
        .map(LuauValue::Bool)
        .map_err(|err| stamp_host_error(file, line, err))
}

fn builtin_physics_apply_torque(
    file: &str,
    line: u32,
    args: &[LuauValue],
    world: &mut World,
    host: &mut dyn ScriptHost,
) -> Result<LuauValue, ScriptError> {
    if args.len() != 2 {
        return Err(make_err(
            file,
            line,
            "physics.apply_torque_impulse(entity, torque) requires 2 arguments",
        ));
    }
    let entity = validate_entity_arg(&args[0], file, line)?;
    let torque = args[1].as_vec3(file, line)?;
    host.apply_torque_impulse(world, entity, torque)
        .map(LuauValue::Bool)
        .map_err(|err| stamp_host_error(file, line, err))
}

fn builtin_audio_play_sfx(
    file: &str,
    line: u32,
    args: &[LuauValue],
    world: &mut World,
) -> Result<LuauValue, ScriptError> {
    if args.len() != 2 {
        return Err(make_err(
            file,
            line,
            "audio.play_sfx(bus_id, gain_db) requires 2 arguments",
        ));
    }
    let bus_id = args[0].as_f32(file, line)? as u16;
    let gain_db = args[1].as_f32(file, line)?;
    world.send_event(ScriptSfxEvent { bus_id, gain_db });
    Ok(LuauValue::Bool(true))
}

fn builtin_audio_set_emitter(
    file: &str,
    line: u32,
    args: &[LuauValue],
    world: &mut World,
) -> Result<LuauValue, ScriptError> {
    if args.len() != 4 {
        return Err(make_err(
            file,
            line,
            "audio.set_emitter(entity, bus_id, gain_db, max_distance) requires 4 arguments",
        ));
    }
    let entity = validate_entity_arg(&args[0], file, line)?;
    let bus_id = args[1].as_f32(file, line)? as u16;
    let gain_db = args[2].as_f32(file, line)?;
    let max_dist = args[3].as_f32(file, line)?;
    Ok(LuauValue::Bool(set_entity_audio_emitter(
        world, entity, bus_id, gain_db, max_dist,
    )))
}

fn builtin_anim_set_param(
    file: &str,
    line: u32,
    args: &[LuauValue],
    world: &mut World,
) -> Result<LuauValue, ScriptError> {
    if args.len() != 3 {
        return Err(make_err(
            file,
            line,
            "anim.set_param(entity, param_id, value) requires 3 arguments",
        ));
    }
    let entity = validate_entity_arg(&args[0], file, line)?;
    let param_id = args[1].as_f32(file, line)? as u16;
    let value = args[2].as_f32(file, line)?;
    if !world.is_alive(entity) {
        return Ok(LuauValue::Bool(false));
    }
    world.send_event(ScriptAnimParamEvent {
        entity,
        param_id,
        value,
    });
    Ok(LuauValue::Bool(true))
}

fn builtin_vfx_spawn_burst(
    file: &str,
    line: u32,
    args: &[LuauValue],
    world: &mut World,
) -> Result<LuauValue, ScriptError> {
    if args.len() != 3 {
        return Err(make_err(
            file,
            line,
            "vfx.spawn_burst(pos, count, speed) requires 3 arguments",
        ));
    }
    let position = args[0].as_vec3(file, line)?;
    let count = args[1].as_f32(file, line)?.max(0.0) as u32;
    let speed = args[2].as_f32(file, line)?.max(0.0);
    world.send_event(ScriptVfxBurstEvent {
        position,
        count,
        speed,
    });
    Ok(LuauValue::Number(f64::from(count)))
}

fn builtin_ai_find_path_next(
    file: &str,
    line: u32,
    args: &[LuauValue],
    world: &World,
    host: &mut dyn ScriptHost,
) -> Result<LuauValue, ScriptError> {
    if args.len() != 2 {
        return Err(make_err(
            file,
            line,
            "ai.find_path_next(start, goal) requires 2 arguments",
        ));
    }
    let start = args[0].as_vec3(file, line)?;
    let goal = args[1].as_vec3(file, line)?;
    host.find_path_next(world, start, goal)
        .map(LuauValue::Vec3)
        .map_err(|err| stamp_host_error(file, line, err))
}

fn builtin_ui_push_caption(
    file: &str,
    line: u32,
    args: &[LuauValue],
    world: &mut World,
) -> Result<LuauValue, ScriptError> {
    if args.len() != 2 {
        return Err(make_err(
            file,
            line,
            "ui.push_caption(speaker_id, duration) requires 2 arguments",
        ));
    }
    let speaker_id = args[0].as_f32(file, line)? as u16;
    let duration_sec = args[1].as_f32(file, line)?;
    world.send_event(ScriptCaptionEvent {
        speaker_id,
        duration_sec,
    });
    Ok(LuauValue::Bool(true))
}

pub(crate) fn set_entity_audio_emitter(
    world: &mut World,
    entity: Entity,
    bus_id: u16,
    gain_db: f32,
    max_distance: f32,
) -> bool {
    if !world.is_alive(entity) {
        return false;
    }
    let tick = world.tick;
    world.audio_emitters.insert_tracked(
        entity,
        AudioEmitter {
            bus_id,
            gain_db,
            occluded: false,
            attenuation: (1.0 / max_distance.max(1.0)).clamp(0.01, 1.0),
        },
        tick,
    );
    true
}
