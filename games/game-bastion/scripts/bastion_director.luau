-- Bastion Reference Gameplay Director Script (executed by monorok-script LuauVm)
function on_setup()
    state.sentinel = world.spawn(vec3(0.0, 3.0, -12.0))
    state.ticks = 0
    for i = 1, 2 do
        local x_off: number = (i * 8.0) - 12.0
        local _pylon = world.spawn(vec3(x_off, 2.0, -16.0))
    end
end

function on_fixed_update(dt: number)
    state.ticks = state.ticks + 1
    local patrol_step: number = 2.0 * dt
    world.translate(state.sentinel, vec3(patrol_step, 0.0, 0.0))
end
