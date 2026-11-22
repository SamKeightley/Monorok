import test from 'node:test';
import assert from 'node:assert/strict';
import {
  addBindingToAction,
  applyDeterministicDeadzone,
  DEFAULT_GAME_ACTIONS,
  evaluateActionStates,
  INITIAL_RAW_INPUT_STATE,
  removeBindingFromAction,
} from './inputAbstraction';

test('applyDeterministicDeadzone zeros values inside deadzone and quantizes outside', () => {
  assert.equal(applyDeterministicDeadzone(0.05, 0.12), 0);
  assert.equal(applyDeterministicDeadzone(-0.11, 0.12), 0);
  assert.equal(applyDeterministicDeadzone(1.0, 0.12), 1);
  assert.equal(applyDeterministicDeadzone(-1.0, 0.12), -1);
  const mid = applyDeterministicDeadzone(0.56, 0.12);
  assert.equal(mid, 0.5);
});

test('evaluateActionStates resolves keyboard, mouse, and gamepad inputs uniformly', () => {
  const states = evaluateActionStates(DEFAULT_GAME_ACTIONS, {
    ...INITIAL_RAW_INPUT_STATE,
    pressedKeys: ['KeyW', 'Space'],
    pressedMouseButtons: ['MouseLeft'],
    gamepadAxes: { ...INITIAL_RAW_INPUT_STATE.gamepadAxes, leftX: -0.78 },
  });

  const forward = states.find((s) => s.actionId === 'move_forward')!;
  const strafe = states.find((s) => s.actionId === 'move_strafe')!;
  const jump = states.find((s) => s.actionId === 'jump')!;
  const strike = states.find((s) => s.actionId === 'primary_strike')!;

  assert.equal(forward.value, 1);
  assert.equal(forward.active, true);
  assert.ok(strafe.value < -0.5);
  assert.equal(jump.active, true);
  assert.equal(strike.active, true);
});

test('addBindingToAction prevents duplicate bindings and removeBindingFromAction removes cleanly', () => {
  const added = addBindingToAction(DEFAULT_GAME_ACTIONS, 'interact', {
    id: 'test-f',
    device: 'keyboard',
    code: 'KeyF',
    label: 'Key F',
  });
  assert.equal(added.error, null);

  const dup = addBindingToAction(added.actions, 'interact', {
    id: 'test-f-2',
    device: 'keyboard',
    code: 'KeyF',
    label: 'Key F',
  });
  assert.ok(dup.error !== null);

  const interactBefore = added.actions.find((a) => a.id === 'interact')!;
  const removedId = interactBefore.bindings[interactBefore.bindings.length - 1].id;
  const afterRemove = removeBindingFromAction(added.actions, 'interact', removedId);
  assert.equal(
    afterRemove.find((a) => a.id === 'interact')!.bindings.length,
    interactBefore.bindings.length - 1,
  );
});
