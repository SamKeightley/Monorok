import test from 'node:test';
import assert from 'node:assert/strict';
import {
  DeterministicEcsWorld,
  validateEntitySpawnName,
  verifyEcsDeterminism,
} from './ecs';

test('ECS world executes deterministic ordered stages and produces bit-exact FNV-1a parity', () => {
  const result = verifyEcsDeterminism(0x524f4b31, 40);
  assert.equal(result.matched, true);
  assert.equal(result.hashA, result.hashB);
  assert.equal(result.ticksVerified, 40);
});

test('ECS generational entity slots recycle deterministically after despawn', () => {
  const world = new DeterministicEcsWorld(0x524f4b31);
  const initial = world.snapshot();
  assert.equal(initial.entities.length, 5);

  const removed = world.despawnEntity(1);
  assert.equal(removed, true);
  assert.equal(world.snapshot().freeSlotCount, 1);

  const respawned = world.spawnEntity({
    name: 'Recycled Pillar',
    includeTransform: true,
    includeVelocity: false,
    includePhysicsBody: true,
    includeRenderable: true,
    includeAudioEmitter: false,
    bodyType: 'static',
  });

  assert.equal(respawned.id.index, 1);
  assert.equal(respawned.id.generation, 2);
});

test('PhysicsIntegrationSystem moves dynamic entities under gravity and grounds them', () => {
  const world = new DeterministicEcsWorld(0x524f4b31);
  const startY = world.snapshot().entities[1].transform!.y;

  for (let i = 0; i < 240; i++) {
    world.stepTick();
  }

  const after = world.snapshot().entities[1];
  assert.ok(after.transform!.y < startY, 'Dynamic entity should fall under gravity');
  assert.equal(after.physicsBody!.grounded, true);
});

test('validateEntitySpawnName enforces non-empty bounded entity names', () => {
  assert.equal(validateEntitySpawnName('').valid, false);
  assert.equal(validateEntitySpawnName('   ').valid, false);
  assert.equal(validateEntitySpawnName('a'.repeat(40)).valid, false);
  assert.equal(validateEntitySpawnName('Obsidian Pillar').valid, true);
});
