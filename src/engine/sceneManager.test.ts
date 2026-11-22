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
