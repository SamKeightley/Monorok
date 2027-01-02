import test from 'node:test';
import assert from 'node:assert/strict';
import {
  computeSafetyMetrics,
  DEFAULT_WORKSPACE_CONFIG,
  generateCargoWorkspaceToml,
  MONOROK_CRATES,
  validateCrateName,
} from './workspaceGenerator';

test('safety metrics reflect high Safe Rust ratio with isolated HAL crates', () => {
  const metrics = computeSafetyMetrics();
  assert.ok(metrics.safeCodePct > 94, `Expected >94% safe code, got ${metrics.safeCodePct}%`);
  assert.equal(metrics.halCrates, 4);
  assert.equal(metrics.safeCrates + metrics.halCrates, metrics.totalCrates);
});

test('validateCrateName enforces valid Cargo package names and deduplication', () => {
  assert.equal(validateCrateName('', []).valid, false);
  assert.equal(validateCrateName('Bad Name!', []).valid, false);
  assert.equal(validateCrateName('123-invalid', []).valid, false);
  assert.equal(validateCrateName('game-bastion', ['game-bastion']).valid, false);

  const ok = validateCrateName('game-monolith', ['game-bastion']);
  assert.equal(ok.valid, true);
  assert.equal(ok.normalized, 'game-monolith');
  assert.equal(ok.error, null);
});

test('generateCargoWorkspaceToml outputs selected backends and game crates', () => {
  const toml = generateCargoWorkspaceToml({
    ...DEFAULT_WORKSPACE_CONFIG,
    backends: { dx12: true, vulkan: true, metal: false },
    subsystems: {
      joltPhysics: true,
      spatialAudio: true,
      deterministicReplay: true,
      editorTools: true,
    },
    gameCrates: ['game-bastion', 'game-monolith'],
  });

  assert.ok(toml.includes('crates/monorok-math'));
  assert.ok(toml.includes('crates/monorok-2d'));
  assert.ok(toml.includes('crates/monorok-codecs'));
  assert.ok(toml.includes('crates/monorok-rhi-dx12'));
  assert.ok(toml.includes('crates/monorok-rhi-vk'));
  assert.ok(!toml.includes('crates/monorok-rhi-metal'));
  assert.ok(toml.includes('crates/monorok-studio'));
  assert.ok(toml.includes('games/game-monolith'));
  assert.ok(toml.includes('unsafe_code = "forbid"'));
});

test('MONOROK_CRATES records monorok-assets depending on monorok-codecs (not inverted)', () => {
  const codecs = MONOROK_CRATES.find((c) => c.name === 'monorok-codecs');
  const assets = MONOROK_CRATES.find((c) => c.name === 'monorok-assets');
  assert.ok(codecs, 'monorok-codecs entry missing');
  assert.ok(assets, 'monorok-assets entry missing');
  assert.equal(codecs.deps.includes('monorok-assets'), false);
  assert.equal(assets.deps.includes('monorok-codecs'), true);
});
