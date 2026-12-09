import test from 'node:test';
import assert from 'node:assert/strict';
import {
  addSceneNode,
  computeResidentSceneMemoryMb,
  createInitialSceneManagerState,
  loadScene,
  nudgeNodeLocalPosition,
  removeSceneNode,
  reparentSceneNode,
  resolveSceneHierarchy,
  switchActiveScene,
  unloadScene,
} from './sceneManager';

test('scene manager loads, switches, and prevents unloading the active scene', () => {
  let state = createInitialSceneManagerState();
  assert.equal(computeResidentSceneMemoryMb(state), 284 + 218);

  // Attempting to unload active scene fails with error
  const blocked = unloadScene(state, 'fjord-monolith');
  assert.ok(blocked.error !== null);

  // Load foundry-core and switch to it
  state = loadScene(state, 'foundry-core');
  assert.equal(computeResidentSceneMemoryMb(state), 284 + 218 + 196);

  state = switchActiveScene(state, 'foundry-core');
  assert.equal(state.activeSceneId, 'foundry-core');
  assert.equal(state.scenes.find((s) => s.id === 'fjord-monolith')!.status, 'loaded');

  // Now unloading fjord-monolith succeeds
  const unloaded = unloadScene(state, 'fjord-monolith');
  assert.equal(unloaded.error, null);
  assert.equal(unloaded.state.scenes.find((s) => s.id === 'fjord-monolith')!.status, 'unloaded');
});

test('transform propagation cascades parent translation to descendants and blocks cycles', () => {
  let state = createInitialSceneManagerState();
  const initialNodes = state.scenes[0].nodes;
  const before = resolveSceneHierarchy(initialNodes);
  const obeliskBefore = before.find((n) => n.id === 'fm-obelisk')!;
  assert.equal(obeliskBefore.worldPosition.x, 8); // 12 + (-4)

  // Move parent BasaltRuinsGroup by +5 on X
  state = nudgeNodeLocalPosition(state, 'fjord-monolith', 'fm-ruins', { x: 5, y: 0, z: 0 });
  const after = resolveSceneHierarchy(state.scenes[0].nodes);
  const obeliskAfter = after.find((n) => n.id === 'fm-obelisk')!;
  assert.equal(obeliskAfter.worldPosition.x, 13);

  // Circular reparenting (parenting BasaltRuinsGroup under its own child CarvedMonolith_A) is rejected
  const cycle = reparentSceneNode(state, 'fjord-monolith', 'fm-ruins', 'fm-obelisk');
  assert.ok(cycle.error !== null);

  // Adding and removing a child node updates hierarchy count cleanly
  const added = addSceneNode(state, 'fjord-monolith', 'fm-ruins', 'StoneArch', 'mesh', {
    x: 2,
    y: 4,
    z: 0,
  });
  assert.equal(added.error, null);
  assert.equal(added.state.scenes[0].nodes.length, initialNodes.length + 1);

  const addedId = added.state.scenes[0].nodes[added.state.scenes[0].nodes.length - 1].id;
  const removed = removeSceneNode(added.state, 'fjord-monolith', addedId);
  assert.equal(removed.error, null);
  assert.equal(removed.state.scenes[0].nodes.length, initialNodes.length);
});

test('scene node ids stay unique after a non-tail delete and missing parents are rejected', () => {
  let state = createInitialSceneManagerState();
  const first = addSceneNode(state, 'fjord-monolith', 'fm-ruins', 'ArchA', 'mesh', {
    x: 0,
    y: 0,
    z: 0,
  });
  const second = addSceneNode(first.state, 'fjord-monolith', 'fm-ruins', 'ArchB', 'mesh', {
    x: 1,
    y: 0,
    z: 0,
  });
  const firstId = first.state.scenes[0].nodes[first.state.scenes[0].nodes.length - 1].id;
  const secondId = second.state.scenes[0].nodes[second.state.scenes[0].nodes.length - 1].id;
  state = removeSceneNode(second.state, 'fjord-monolith', firstId).state;
  const third = addSceneNode(state, 'fjord-monolith', 'fm-ruins', 'ArchC', 'mesh', {
    x: 2,
    y: 0,
    z: 0,
  });
  const ids = third.state.scenes[0].nodes.map((n) => n.id);
  assert.equal(new Set(ids).size, ids.length);
  assert.ok(ids.includes(secondId));
  const thirdId = ids[ids.length - 1];
  assert.notEqual(thirdId, secondId);
  assert.notEqual(thirdId, firstId);

  const missing = reparentSceneNode(third.state, 'fjord-monolith', 'fm-ruins', 'missing-parent');
  assert.ok(missing.error !== null);
});
