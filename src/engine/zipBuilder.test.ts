import test from 'node:test';
import assert from 'node:assert/strict';
import { buildZipArchive, crc32String } from './zipBuilder';

test('crc32String matches standard IEEE 802.3 test vector', () => {
  assert.equal(crc32String('123456789'), 0xcbf43926);
});

test('buildZipArchive produces valid PKZIP headers, central directory, and EOCD', () => {
  const archive = buildZipArchive([
    { path: '/Cargo.toml', content: '[workspace]\nresolver = "2"\n' },
    { path: 'crates/monorok-core/src/lib.rs', content: '#![forbid(unsafe_code)]\n' },
  ]);

  const view = new DataView(archive.buffer, archive.byteOffset, archive.byteLength);

  // Local file header signature at byte 0
  assert.equal(view.getUint32(0, true), 0x04034b50);

  // End of Central Directory signature 22 bytes from end
  const eocdOffset = archive.byteLength - 22;
  assert.equal(view.getUint32(eocdOffset, true), 0x06054b50);
  assert.equal(view.getUint16(eocdOffset + 8, true), 2);

  // Central directory signature at advertised offset
  const cdOffset = view.getUint32(eocdOffset + 16, true);
  assert.equal(view.getUint32(cdOffset, true), 0x02014b50);

  // Stripped leading slash and preserved exact file payload
  const decodedAscii = new TextDecoder().decode(archive);
  assert.equal(decodedAscii.includes('Cargo.toml[workspace]'), true);
  assert.equal(decodedAscii.includes('/Cargo.toml'), false);
  assert.equal(decodedAscii.includes('#![forbid(unsafe_code)]'), true);
});
