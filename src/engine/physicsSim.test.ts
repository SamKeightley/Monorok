import test from 'node:test';
import assert from 'node:assert/strict';
import {
  createPhysicsWorld,
  stepPhysicsWorld,
  verifyDeterministicReplay,
  WORLD_HEIGHT,
} from './physicsSim';

test('physics simulation produces bit-exact FNV-1a hashes across identical runs', () => {
  let simA = createPhysicsWorld('monolith_stack', 0x4d4f4e4f);
  let simB = createPhysicsWorld('monolith_stack', 0x4d4f4e4f);

  for (let i = 0; i < 45; i++) {
    simA = stepPhysicsWorld(simA);
    simB = stepPhysicsWorld(simB);
  }

  assert.equal(simA.frame, 45);
  assert.equal(simA.stateHash, simB.stateHash);

  const replay = verifyDeterministicReplay('monolith_stack', 0x4d4f4e4f, 45, simA.stateHash);
  assert.equal(replay.matched, true);
  assert.equal(replay.replayHash, simA.stateHash);
});

test('different seeds diverge deterministically and bodies stay above floor', () => {
  let simA = createPhysicsWorld('bridge_collapse', 0x11112222);
  let simB = createPhysicsWorld('bridge_collapse', 0x99998888);

  for (let i = 0; i < 30; i++) {
    simA = stepPhysicsWorld(simA);
    simB = stepPhysicsWorld(simB);
  }

  assert.notEqual(simA.stateHash, simB.stateHash);
  for (const body of simA.bodies) {
    assert.ok(body.y <= WORLD_HEIGHT + 2, `Body ${body.id} fell below floor bounds`);
  }
});

test('boulder avalanche scenario wakes dynamic bodies and tracks contacts', () => {
  let sim = createPhysicsWorld('boulder_avalanche', 0x4d4f4e4f);
  let maxContacts = 0;
  for (let i = 0; i < 60; i++) {
    sim = stepPhysicsWorld(sim);
    if (sim.contacts.length > maxContacts) maxContacts = sim.contacts.length;
  }
  assert.ok(maxContacts > 0, 'Expected deterministic collision manifolds to be resolved');
});
