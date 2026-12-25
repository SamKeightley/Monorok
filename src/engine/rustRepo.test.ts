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

function isIdentChar(ch: string | undefined): boolean {
  return ch !== undefined && /[A-Za-z0-9_]/.test(ch);
}

function stripRustCommentsAndStrings(src: string): string {
  const out: string[] = [];
  const len = src.length;
  let i = 0;

  while (i < len) {
    const ch = src[i];
    const next = src[i + 1];

    // Line comment: // ...
    if (ch === '/' && next === '/') {
      i += 2;
      while (i < len && src[i] !== '\n') i++;
      continue;
    }

    // Nested block comment: /* ... */
    if (ch === '/' && next === '*') {
      let depth = 1;
      i += 2;
      while (i < len && depth > 0) {
        if (src[i] === '/' && src[i + 1] === '*') {
          depth++;
          i += 2;
        } else if (src[i] === '*' && src[i + 1] === '/') {
          depth--;
          i += 2;
        } else {
          if (src[i] === '\n') out.push('\n');
          i++;
        }
      }
      out.push(' ');
      continue;
    }

    // Raw string literal: r"...", r#"..."#, br#"..."#, cr#"..."#
    const prev = i > 0 ? src[i - 1] : undefined;
    let rawStart = -1;
    if (ch === 'r' && !isIdentChar(prev)) {
      rawStart = i + 1;
    } else if ((ch === 'b' || ch === 'c') && next === 'r' && !isIdentChar(prev)) {
      rawStart = i + 2;
    }
    if (rawStart !== -1) {
      let hashes = 0;
      let j = rawStart;
      while (j < len && src[j] === '#') {
        hashes++;
        j++;
      }
      if (j < len && src[j] === '"') {
        j++;
        const closing = '"' + '#'.repeat(hashes);
        const endIdx = src.indexOf(closing, j);
        out.push('""');
        i = endIdx === -1 ? len : endIdx + closing.length;
        continue;
      }
    }

    // Normal / byte / C string literal: "..."
    if (ch === '"') {
      i++;
      while (i < len) {
        if (src[i] === '\\') {
          i += 2;
        } else if (src[i] === '"') {
          i++;
          break;
        } else {
          i++;
        }
      }
      out.push('""');
      continue;
    }

    // Character / byte literal: 'x', '\n', '\'', '\u{...}' (not lifetime 'a)
    if (ch === "'") {
      if (next === '\\') {
        let j = i + 2;
        while (j < len && src[j] !== "'" && src[j] !== '\n') j++;
        if (j < len && src[j] === "'") {
          out.push("''");
          i = j + 1;
          continue;
        }
      } else if (i + 2 < len && next !== "'") {
        const cp = src.codePointAt(i + 1);
        const step = cp !== undefined && cp > 0xffff ? 2 : 1;
        if (src[i + 1 + step] === "'") {
          out.push("''");
          i = i + 2 + step;
          continue;
        }
      }
    }

    out.push(ch);
    i++;
  }

  return out.join('');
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

test('root Cargo.toml declares all 29 workspace crates and every crate exists on disk with zero external crates', () => {
  const rootToml = fs.readFileSync(path.join(REPO_ROOT, 'Cargo.toml'), 'utf8');
  const allMembers = [...SAFE_CRATES, ...AUDITED_HAL_CRATES];
  assert.equal(allMembers.length, 29);

  for (const member of allMembers) {
    assert.equal(
      rootToml.includes(`"${member}"`),
      true,
      `Missing workspace member ${member} in /Cargo.toml`,
    );
    const cargoPath = path.join(REPO_ROOT, member, 'Cargo.toml');
    assert.equal(fs.existsSync(cargoPath), true, `Missing ${cargoPath}`);

    const cargoSrc = fs.readFileSync(cargoPath, 'utf8');
    let inDepsSection = false;
    for (const rawLine of cargoSrc.split(/\r?\n/)) {
      const line = rawLine.replace(/#.*$/, '').trim();
      if (!line) continue;
      if (line.startsWith('[')) {
        inDepsSection = /^\[(?:(?:dev-|build-)?dependencies|target\.[^\]]+\.(?:dev-|build-)?dependencies)\]$/.test(line);
        continue;
      }
      if (inDepsSection && line.includes('=')) {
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

test('Audited HAL crates enforce #![deny(unsafe_op_in_unsafe_fn)] and SAFETY comments', () => {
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
    assertBalancedDelimiters(src, entryRs);
  }
});
