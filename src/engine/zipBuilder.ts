/**
 * Zero-dependency PKZIP archive builder (STORE method 0, IEEE 802.3 CRC-32, UTF-8 filenames).
 * Produces standard `.zip` archives extractable by macOS Archive Utility, Windows Explorer, and `unzip`.
 */

export interface ZipEntryInput {
  /** Relative POSIX path inside the archive (no leading `/`), e.g. `crates/monorok-core/src/lib.rs` */
  path: string;
  /** UTF-8 text content of the file */
  content: string;
}

const CRC32_TABLE: Uint32Array = (() => {
  const table = new Uint32Array(256);
  for (let i = 0; i < 256; i++) {
    let c = i;
    for (let k = 0; k < 8; k++) {
      c = (c & 1) !== 0 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    }
    table[i] = c >>> 0;
  }
  return table;
})();

export function crc32Bytes(bytes: Uint8Array): number {
  let crc = 0xffffffff;
  for (let i = 0; i < bytes.length; i++) {
    crc = CRC32_TABLE[(crc ^ bytes[i]) & 0xff] ^ (crc >>> 8);
  }
  return (crc ^ 0xffffffff) >>> 0;
}

export function crc32String(text: string): number {
  return crc32Bytes(new TextEncoder().encode(text));
}

export function buildZipArchive(entries: ZipEntryInput[]): Uint8Array<ArrayBuffer> {
  const encoder = new TextEncoder();
  const prepared = entries.map((entry) => {
    const cleanPath = entry.path.replace(/^\/+/, '');
    const nameBytes = encoder.encode(cleanPath);
    const dataBytes = encoder.encode(entry.content);
    const crc = crc32Bytes(dataBytes);
    return { nameBytes, dataBytes, crc };
  });

  // Fixed MS-DOS timestamp (2026-03-01 12:00:00) for deterministic archive bytes
  const dosTime = (12 << 11) | (0 << 5) | 0;
  const dosDate = ((2026 - 1980) << 9) | (3 << 5) | 1;

  let localSectionBytes = 0;
  let centralDirBytes = 0;
  for (const item of prepared) {
    localSectionBytes += 30 + item.nameBytes.length + item.dataBytes.length;
    centralDirBytes += 46 + item.nameBytes.length;
  }

  const totalSize = localSectionBytes + centralDirBytes + 22;
  const buffer = new ArrayBuffer(totalSize);
  const out = new Uint8Array(buffer);
  const view = new DataView(buffer);

  let offset = 0;
  const localHeaderOffsets: number[] = [];

  // 1. Local File Headers + File Payloads
  for (const item of prepared) {
    localHeaderOffsets.push(offset);
    view.setUint32(offset + 0, 0x04034b50, true); // Local file header signature
    view.setUint16(offset + 4, 20, true); // Version needed to extract (2.0)
    view.setUint16(offset + 6, 0x0800, true); // General purpose bit flag (bit 11 = UTF-8)
    view.setUint16(offset + 8, 0, true); // Compression method (0 = STORE)
    view.setUint16(offset + 10, dosTime, true);
    view.setUint16(offset + 12, dosDate, true);
    view.setUint32(offset + 14, item.crc, true);
    view.setUint32(offset + 18, item.dataBytes.length, true); // Compressed size
    view.setUint32(offset + 22, item.dataBytes.length, true); // Uncompressed size
    view.setUint16(offset + 26, item.nameBytes.length, true);
    view.setUint16(offset + 28, 0, true); // Extra field length
    offset += 30;

    out.set(item.nameBytes, offset);
    offset += item.nameBytes.length;

    out.set(item.dataBytes, offset);
    offset += item.dataBytes.length;
  }

  const centralDirStart = offset;

  // 2. Central Directory Headers
  for (let i = 0; i < prepared.length; i++) {
    const item = prepared[i];
    view.setUint32(offset + 0, 0x02014b50, true); // Central directory signature
    view.setUint16(offset + 4, (3 << 8) | 20, true); // Version made by UNIX / 2.0
    view.setUint16(offset + 6, 20, true); // Version needed
    view.setUint16(offset + 8, 0x0800, true); // UTF-8 flag
    view.setUint16(offset + 10, 0, true); // STORE
    view.setUint16(offset + 12, dosTime, true);
    view.setUint16(offset + 14, dosDate, true);
    view.setUint32(offset + 16, item.crc, true);
    view.setUint32(offset + 20, item.dataBytes.length, true);
    view.setUint32(offset + 24, item.dataBytes.length, true);
    view.setUint16(offset + 28, item.nameBytes.length, true);
    view.setUint16(offset + 30, 0, true); // Extra length
    view.setUint16(offset + 32, 0, true); // Comment length
    view.setUint16(offset + 34, 0, true); // Disk number start
    view.setUint16(offset + 36, 1, true); // Internal file attributes (text)
    view.setUint32(offset + 38, (0o100644 << 16) >>> 0, true); // POSIX 0644 permissions
    view.setUint32(offset + 42, localHeaderOffsets[i], true);
    offset += 46;

    out.set(item.nameBytes, offset);
    offset += item.nameBytes.length;
  }

  const centralDirLength = offset - centralDirStart;

  // 3. End of Central Directory Record (EOCD)
  view.setUint32(offset + 0, 0x06054b50, true);
  view.setUint16(offset + 4, 0, true); // Disk number
  view.setUint16(offset + 6, 0, true); // Disk where central dir starts
  view.setUint16(offset + 8, prepared.length, true);
  view.setUint16(offset + 10, prepared.length, true);
  view.setUint32(offset + 12, centralDirLength, true);
  view.setUint32(offset + 16, centralDirStart, true);
  view.setUint16(offset + 20, 0, true); // Archive comment length

  return out;
}
