import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';

const REPO_ROOT = process.cwd();

const SAFE_CRATES = [
  'crates/monorok-math',
  'crates/monorok-core',
  'crates/monorok-sim',
  'crates/monorok-2d',
  'crates/monorok-codecs',
  'crates/monorok-ecs',
  'crates/monorok-scene',
  'crates/monorok-input',
  'crates/monorok-physics',
  'crates/monorok-ai',
  'crates/monorok-city',
  'crates/monorok-audio',
  'crates/monorok-assets',
  'crates/monorok-shader',
  'crates/monorok-anim',
  'crates/monorok-ui',
  'crates/monorok-script',
  'crates/monorok-rhi',
  'crates/monorok-render',
  'crates/monorok-replay',
  'crates/monorok-net',
  'crates/monorok',
  'crates/monorok-studio',
  'crates/monorok-cli',
  'examples',
  'games/game-bastion',
];

const AUDITED_HAL_CRATES = [
  'crates/monorok-rhi-dx12',
  'crates/monorok-rhi-vk',
  'crates/monorok-rhi-metal',
  'crates/monorok-platform',
];

function stripRustCommentsAndStrings(src: string): string {
  return src
    .replace(/\/\/[^\n]*/g, '')
    .replace(/"(?:\\.|[^"\\])*"/g, '""');
}

function assertBalancedDelimiters(src: string, filePath: string): void {
  const cleaned = stripRustCommentsAndStrings(src);
  const stack: string[] = [];
  const pairs: Record<string, string> = { ')': '(', ']': '[', '}': '{' };
  for (const ch of cleaned) {
    if (ch === '(' || ch === '[' || ch === '{') {
      stack.push(ch);
    } else if (ch === ')' || ch === ']' || ch === '}') {
      const top = stack.pop();
      assert.equal(top, pairs[ch], `Unbalanced delimiter '${ch}' in ${filePath}`);
    }
  }
  assert.equal(stack.length, 0, `Unclosed delimiters ${stack.join('')} in ${filePath}`);
}

test('root Cargo.toml declares all 30 workspace crates and every crate exists on disk with zero external crates', () => {
  const rootToml = fs.readFileSync(path.join(REPO_ROOT, 'Cargo.toml'), 'utf8');
  const allMembers = [...SAFE_CRATES, ...AUDITED_HAL_CRATES];
  assert.equal(allMembers.length, 30);

  for (const member of allMembers) {
    assert.equal(
      rootToml.includes(`"${member}"`),
      true,
      `Missing workspace member ${member} in /Cargo.toml`,
    );
    const cargoPath = path.join(REPO_ROOT, member, 'Cargo.toml');
    assert.equal(fs.existsSync(cargoPath), true, `Missing ${cargoPath}`);

    const cargoSrc = fs.readFileSync(cargoPath, 'utf8');
    const depSection = cargoSrc.split(/\[(?:dev-|build-)?dependencies\]/).slice(1).join('\n');
    for (const rawLine of depSection.split('\n')) {
      const line = rawLine.replace(/#.*$/, '').trim();
      if (!line || line.startsWith('[')) continue;
      if (line.includes('=')) {
        assert.equal(
          line.includes('workspace = true') || line.includes('path ='),
          true,
          `External crate dependency detected in ${member}/Cargo.toml: ${line}`,
        );
      }
    }

    const entryRs = member.startsWith('games/')
      ? path.join(REPO_ROOT, member, 'src', 'main.rs')
      : path.join(REPO_ROOT, member, 'src', 'lib.rs');
    assert.equal(fs.existsSync(entryRs), true, `Missing ${entryRs}`);
  }
});

test('Safe Rust crates enforce #![forbid(unsafe_code)] and contain zero unsafe blocks', () => {
  for (const member of SAFE_CRATES) {
    const entryRs = member.startsWith('games/')
      ? path.join(REPO_ROOT, member, 'src', 'main.rs')
      : path.join(REPO_ROOT, member, 'src', 'lib.rs');
    const src = fs.readFileSync(entryRs, 'utf8');
    const firstLine = src.split('\n')[0]?.trim();
    assert.equal(
      firstLine,
      '#![forbid(unsafe_code)]',
      `${member} must start with #![forbid(unsafe_code)]`,
    );

    const stripped = stripRustCommentsAndStrings(src);
    assert.equal(
      /\bunsafe\b/.test(stripped),
      false,
      `${member} contains 'unsafe' keyword despite forbid(unsafe_code)`,
    );
    assertBalancedDelimiters(src, entryRs);
  }
});

test('Audited HAL crates enforce #![deny(unsafe_op_in_unsafe_fn)], SAFETY comments, and Rust 1.75 compatibility', () => {
  for (const member of AUDITED_HAL_CRATES) {
    const entryRs = path.join(REPO_ROOT, member, 'src', 'lib.rs');
    const src = fs.readFileSync(entryRs, 'utf8');
    const firstLine = src.split('\n')[0]?.trim();
    assert.equal(
      firstLine,
      '#![deny(unsafe_op_in_unsafe_fn)]',
      `${member} must start with #![deny(unsafe_op_in_unsafe_fn)]`,
    );
    assert.equal(src.includes('// SAFETY:'), true, `${member} must document // SAFETY: invariants`);
    assert.equal(
      src.includes('&raw const'),
      false,
      `${member} must use std::ptr::addr_of! for Rust 1.75 compatibility`,
    );
    assertBalancedDelimiters(src, entryRs);
  }
});
