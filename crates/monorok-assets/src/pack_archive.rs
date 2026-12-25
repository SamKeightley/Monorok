//! Clean-room LZ4 block compressor/decompressor, alignment-preserving `.mrkpak` shipping pack
//! archive (`AST-009`), and priority-ordered asynchronous mip/sector streaming queue (`AST-008`).

use std::collections::{BTreeMap, BinaryHeap};

use monorok_core::{Fnv64Hasher, StableId};

use crate::AssetError;

pub const MRKPAK_MAGIC: [u8; 4] = *b"MPK1";

// ============================================================================
// Clean-Room Safe Rust LZ4 Block Codec (`AST-009`)
// ============================================================================

fn write_ext_len(out: &mut Vec<u8>, mut rem: usize) {
    while rem >= 255 {
        out.push(255);
        rem -= 255;
    }
    out.push(rem as u8);
}

fn read_u32_at(src: &[u8], pos: usize) -> u32 {
    u32::from_le_bytes([src[pos], src[pos + 1], src[pos + 2], src[pos + 3]])
}

/// Compresses `input` into a standard LZ4 raw block with a 4-byte uncompressed-size prefix (`AST-009`).
#[must_use]
pub fn lz4_compress(input: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(input.len() + 16);
    out.extend_from_slice(&(input.len() as u32).to_le_bytes());
    if input.is_empty() {
        return out;
    }
    if input.len() < 13 {
        let lit_len = input.len();
        out.push((lit_len as u8) << 4);
        out.extend_from_slice(input);
        return out;
    }

    let mut hash_table = vec![0usize; 4096];
    let mut anchor = 0usize;
    let mut pos = 0usize;
    let limit = input.len() - 5;

    while pos + 4 <= limit {
        let seq = read_u32_at(input, pos);
        let h = ((seq.wrapping_mul(2_654_435_761)) >> 20) as usize & 4095;
        let cand = hash_table[h];
        hash_table[h] = pos;

        let offset = pos.saturating_sub(cand);
        if offset > 0 && offset <= 65_535 && read_u32_at(input, cand) == seq {
            let lit_len = pos - anchor;
            let mut match_len = 4usize;
            while pos + match_len < limit && input[cand + match_len] == input[pos + match_len] {
                match_len += 1;
            }

            let lit_tok = lit_len.min(15) as u8;
            let mat_tok = (match_len - 4).min(15) as u8;
            out.push((lit_tok << 4) | mat_tok);
            if lit_len >= 15 {
                write_ext_len(&mut out, lit_len - 15);
            }
            out.extend_from_slice(&input[anchor..pos]);
            out.extend_from_slice(&(offset as u16).to_le_bytes());
            if match_len - 4 >= 15 {
                write_ext_len(&mut out, match_len - 4 - 15);
            }

            pos += match_len;
            anchor = pos;
        } else {
            pos += 1;
        }
    }

    // Trailing literals required by LZ4 block end rules.
    let last_lits = input.len() - anchor;
    let lit_tok = last_lits.min(15) as u8;
    out.push(lit_tok << 4);
    if last_lits >= 15 {
        write_ext_len(&mut out, last_lits - 15);
    }
    out.extend_from_slice(&input[anchor..]);
    out
}

/// Hard cap on LZ4 uncompressed output. Claimed lengths above this are rejected before allocation.
pub const LZ4_MAX_UNCOMPRESSED_BYTES: usize = 64 * 1024 * 1024;

/// Decompresses an [`lz4_compress`] block in 100% Safe Rust (`AST-009`).
///
/// # Errors
/// Returns [`AssetError::PayloadOutOfBounds`] if the LZ4 stream is truncated, over the size cap, or malformed.
pub fn lz4_decompress(compressed: &[u8]) -> Result<Vec<u8>, AssetError> {
    lz4_decompress_capped(compressed, LZ4_MAX_UNCOMPRESSED_BYTES, None)
}

/// Same as [`lz4_decompress`], additionally clamping to `toc_uncompressed` when the pack TOC recorded it.
///
/// # Errors
/// Returns [`AssetError::PayloadOutOfBounds`] if the stream is truncated, claims more than `hard_cap`
/// or `toc_uncompressed`, or is malformed.
pub fn lz4_decompress_capped(
    compressed: &[u8],
    hard_cap: usize,
    toc_uncompressed: Option<usize>,
) -> Result<Vec<u8>, AssetError> {
    if compressed.len() < 4 {
        return Err(AssetError::TruncatedHeader {
            actual_bytes: compressed.len(),
        });
    }
    let expected_len =
        u32::from_le_bytes([compressed[0], compressed[1], compressed[2], compressed[3]]) as usize;
    let cap = toc_uncompressed.map_or(hard_cap, |n| n.min(hard_cap));
    if expected_len > cap {
        return Err(AssetError::PayloadOutOfBounds {
            offset: 0,
            len: expected_len as u64,
            file_len: cap,
        });
    }
    let mut out = Vec::new();
    let mut cursor = 4usize;

    let file_len = compressed.len();
    let oob = |off: usize| AssetError::PayloadOutOfBounds {
        offset: off as u64,
        len: 1,
        file_len,
    };

    while cursor < compressed.len() {
        let token = compressed[cursor];
        cursor += 1;

        let mut lit_len = usize::from(token >> 4);
        if lit_len == 15 {
            loop {
                let b = *compressed.get(cursor).ok_or_else(|| oob(cursor))?;
                cursor += 1;
                lit_len += usize::from(b);
                if b != 255 {
                    break;
                }
            }
        }

        let lit_end = cursor.checked_add(lit_len).ok_or_else(|| oob(cursor))?;
        let lits = compressed.get(cursor..lit_end).ok_or_else(|| oob(cursor))?;
        if out.len().saturating_add(lits.len()) > cap {
            return Err(AssetError::PayloadOutOfBounds {
                offset: cursor as u64,
                len: lits.len() as u64,
                file_len: cap,
            });
        }
        out.extend_from_slice(lits);
        cursor = lit_end;

        if cursor >= compressed.len() {
            break;
        }

        let off_lo = *compressed.get(cursor).ok_or_else(|| oob(cursor))?;
        let off_hi = *compressed.get(cursor + 1).ok_or_else(|| oob(cursor + 1))?;
        cursor += 2;
        let offset = usize::from(u16::from_le_bytes([off_lo, off_hi]));
        if offset == 0 || offset > out.len() {
            return Err(oob(cursor));
        }

        let mut match_len = usize::from(token & 0x0F) + 4;
        if (token & 0x0F) == 15 {
            loop {
                let b = *compressed.get(cursor).ok_or_else(|| oob(cursor))?;
                cursor += 1;
                match_len += usize::from(b);
                if b != 255 {
                    break;
                }
            }
        }
        if out.len().saturating_add(match_len) > cap {
            return Err(AssetError::PayloadOutOfBounds {
                offset: cursor as u64,
                len: match_len as u64,
                file_len: cap,
            });
        }

        for _ in 0..match_len {
            let b = out[out.len() - offset];
            out.push(b);
        }
    }

    if out.len() != expected_len {
        return Err(AssetError::PayloadOutOfBounds {
            offset: 0,
            len: expected_len as u64,
            file_len: out.len(),
        });
    }
    Ok(out)
}

// ============================================================================
// Content-Addressed `.mrkpak` Shipping Archive (`AST-009`)
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PackTocEntry {
    pub stable_id: StableId,
    pub offset: u64,
    pub stored_bytes: u64,
    pub uncompressed_bytes: u64,
    pub compressed_lz4: bool,
    pub content_fnv64: u64,
}

/// Bundles cooked `.mrk` assets into a single 64-byte-aligned `.mrkpak` archive (`AST-009`).
#[derive(Clone, Debug, Default)]
pub struct MrkPackBuilder {
    items: BTreeMap<StableId, (Vec<u8>, bool)>,
}

impl MrkPackBuilder {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            items: BTreeMap::new(),
        }
    }

    pub fn add_asset(&mut self, id: StableId, bytes: Vec<u8>, allow_lz4: bool) {
        self.items.insert(id, (bytes, allow_lz4));
    }

    #[must_use]
    pub fn build(&self) -> Vec<u8> {
        let count = self.items.len();
        // Header: 16 bytes (`MPK1`, version=1, entry_count: u32, reserved=0).
        // Each TOC entry: 48 bytes (`stable_id: 16`, `offset: 8`, `stored: 8`, `uncomp: 8`, `fnv64: 8`, high bit of `uncomp` = lz4 flag? Better: 56 -> 64 bytes per TOC entry!).
        let toc_offset = 64usize;
        let data_start_unaligned = toc_offset + count * 64;
        let mut cursor = data_start_unaligned.div_ceil(64) * 64;

        let mut toc_bytes = Vec::with_capacity(count * 64);
        let mut payload_blob = Vec::new();

        for (&stable_id, (raw, allow_lz4)) in &self.items {
            let mut h = Fnv64Hasher::new();
            h.write_bytes(raw);
            let fnv64 = h.finish();

            let (stored_slice, is_lz4) = if *allow_lz4 {
                let comp = lz4_compress(raw);
                if comp.len() < raw.len() {
                    (comp, true)
                } else {
                    (raw.clone(), false)
                }
            } else {
                (raw.clone(), false)
            };

            while (toc_offset + count * 64 + payload_blob.len()) < cursor {
                payload_blob.push(0);
            }
            let entry_offset = cursor as u64;
            let stored_len = stored_slice.len() as u64;
            let uncomp_len = raw.len() as u64;

            toc_bytes.extend_from_slice(&stable_id.0.to_le_bytes());
            toc_bytes.extend_from_slice(&entry_offset.to_le_bytes());
            toc_bytes.extend_from_slice(&stored_len.to_le_bytes());
            toc_bytes.extend_from_slice(&uncomp_len.to_le_bytes());
            toc_bytes.extend_from_slice(&fnv64.to_le_bytes());
            toc_bytes.extend_from_slice(&u32::from(is_lz4).to_le_bytes());
            toc_bytes.extend_from_slice(&[0u8; 12]);
            debug_assert_eq!(toc_bytes.len() % 64, 0);

            payload_blob.extend_from_slice(&stored_slice);
            while payload_blob.len() % 64 != 0 {
                payload_blob.push(0);
            }
            cursor = toc_offset + count * 64 + payload_blob.len();
        }

        let mut out = Vec::with_capacity(cursor);
        out.extend_from_slice(&MRKPAK_MAGIC);
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&(count as u32).to_le_bytes());
        out.extend_from_slice(&[0u8; 52]);
        debug_assert_eq!(out.len(), 64);
        out.extend_from_slice(&toc_bytes);
        out.extend_from_slice(&payload_blob);
        out
    }
}

/// Reader over an in-memory or `mmap`'d `.mrkpak` archive (`AST-009`).
#[derive(Clone, Debug)]
pub struct MrkPackArchive<'a> {
    bytes: &'a [u8],
    toc: BTreeMap<StableId, PackTocEntry>,
}

impl<'a> MrkPackArchive<'a> {
    /// Parses the 64-byte header and table of contents of a `.mrkpak` archive.
    ///
    /// # Errors
    /// Returns [`AssetError`] if magic or bounds are invalid.
    pub fn open(bytes: &'a [u8]) -> Result<Self, AssetError> {
        if bytes.len() < 64 {
            return Err(AssetError::TruncatedHeader {
                actual_bytes: bytes.len(),
            });
        }
        let magic = [bytes[0], bytes[1], bytes[2], bytes[3]];
        if magic != MRKPAK_MAGIC {
            return Err(AssetError::InvalidMagic { found: magic });
        }
        let count = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
        let toc_bytes_len = count
            .checked_mul(64)
            .ok_or(AssetError::PayloadOutOfBounds {
                offset: 64,
                len: (count as u64).saturating_mul(64),
                file_len: bytes.len(),
            })?;
        let toc_end = 64usize
            .checked_add(toc_bytes_len)
            .ok_or(AssetError::PayloadOutOfBounds {
                offset: 64,
                len: toc_bytes_len as u64,
                file_len: bytes.len(),
            })?;
        if toc_end > bytes.len() {
            return Err(AssetError::PayloadOutOfBounds {
                offset: 64,
                len: toc_bytes_len as u64,
                file_len: bytes.len(),
            });
        }

        let mut toc = BTreeMap::new();
        for idx in 0..count {
            let s = &bytes[64 + idx * 64..64 + (idx + 1) * 64];
            let mut id_b = [0u8; 16];
            id_b.copy_from_slice(&s[0..16]);
            let stable_id = StableId(u128::from_le_bytes(id_b));

            let read_u64 = |off: usize| {
                let mut b = [0u8; 8];
                b.copy_from_slice(&s[off..off + 8]);
                u64::from_le_bytes(b)
            };
            let entry = PackTocEntry {
                stable_id,
                offset: read_u64(16),
                stored_bytes: read_u64(24),
                uncompressed_bytes: read_u64(32),
                content_fnv64: read_u64(40),
                compressed_lz4: u32::from_le_bytes([s[48], s[49], s[50], s[51]]) != 0,
            };
            toc.insert(stable_id, entry);
        }
        Ok(Self { bytes, toc })
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.toc.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.toc.is_empty()
    }

    /// Reads and (if LZ4-compressed) decompresses an asset by [`StableId`].
    ///
    /// # Errors
    /// Returns [`AssetError`] if missing, out-of-bounds, or checksum fails.
    pub fn extract(&self, id: StableId) -> Result<Vec<u8>, AssetError> {
        let entry = self
            .toc
            .get(&id)
            .ok_or(AssetError::UnknownAssetKind { raw: 404 })?;
        let oob = || AssetError::PayloadOutOfBounds {
            offset: entry.offset,
            len: entry.stored_bytes,
            file_len: self.bytes.len(),
        };
        let start = usize::try_from(entry.offset).map_err(|_| oob())?;
        let stored_len = usize::try_from(entry.stored_bytes).map_err(|_| oob())?;
        let end = start.checked_add(stored_len).ok_or_else(oob)?;
        let raw_slice = self.bytes.get(start..end).ok_or_else(oob)?;
        let data = if entry.compressed_lz4 {
            lz4_decompress_capped(
                raw_slice,
                LZ4_MAX_UNCOMPRESSED_BYTES,
                Some(entry.uncompressed_bytes as usize),
            )?
        } else {
            raw_slice.to_vec()
        };
        let mut h = Fnv64Hasher::new();
        h.write_bytes(&data);
        if h.finish() != entry.content_fnv64 {
            return Err(AssetError::ChecksumMismatch {
                expected: entry.content_fnv64,
                actual: h.finish(),
            });
        }
        Ok(data)
    }
}

// ============================================================================
// Priority-Driven Asynchronous Mip & Sector Streaming Queue (`AST-008`)
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StreamRequest {
    pub priority_milli: u32,
    pub target_mip: u8,
    pub asset_id: StableId,
}

impl Ord for StreamRequest {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.priority_milli
            .cmp(&other.priority_milli)
            .then_with(|| self.target_mip.cmp(&other.target_mip).reverse())
            .then_with(|| self.asset_id.0.cmp(&other.asset_id.0))
    }
}

impl PartialOrd for StreamRequest {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

/// Schedules high-mip texture tails and scene chunks by screen-space coverage priority (`AST-008`).
#[derive(Clone, Debug, Default)]
pub struct AsyncStreamingQueue {
    heap: BinaryHeap<StreamRequest>,
}

impl AsyncStreamingQueue {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            heap: BinaryHeap::new(),
        }
    }

    pub fn enqueue(&mut self, asset_id: StableId, target_mip: u8, screen_coverage_ratio: f32) {
        let priority_milli = (screen_coverage_ratio.clamp(0.0, 100.0) * 1000.0).round() as u32;
        self.heap.push(StreamRequest {
            priority_milli,
            target_mip,
            asset_id,
        });
    }

    pub fn pop_highest_priority(&mut self) -> Option<StreamRequest> {
        self.heap.pop()
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.heap.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.heap.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lz4_rejects_a_claimed_length_above_the_cap_before_allocating() {
        let mut blob = (u32::MAX).to_le_bytes().to_vec();
        blob.extend_from_slice(&[0, 0]);
        let err = lz4_decompress(&blob).expect_err("huge claim");
        assert!(matches!(err, AssetError::PayloadOutOfBounds { .. }));
        let round = b"monorok-lz4-cap";
        let compressed = lz4_compress(round);
        assert_eq!(lz4_decompress(&compressed).unwrap(), round);
    }

    #[test]
    fn lz4_rejects_header_length_over_cap_before_parsing_literals() {
        let raw: Vec<u8> = (0u8..100).collect();
        let compressed = lz4_compress(&raw);
        assert_eq!(
            lz4_decompress_capped(&compressed, 50, None),
            Err(AssetError::PayloadOutOfBounds {
                offset: 0,
                len: 100,
                file_len: 50,
            })
        );
        assert_eq!(lz4_decompress_capped(&compressed, 100, None).unwrap(), raw);
    }

    #[test]
    fn lz4_rejects_match_offset_past_output_start_or_zero() {
        let mut past_start = Vec::new();
        past_start.extend_from_slice(&10u32.to_le_bytes());
        past_start.push(0x10); // 1 literal, 4-byte match
        past_start.push(b'A');
        past_start.extend_from_slice(&5u16.to_le_bytes()); // offset 5 > out.len() (1)
        assert!(matches!(
            lz4_decompress(&past_start),
            Err(AssetError::PayloadOutOfBounds { .. })
        ));

        let mut zero_off = Vec::new();
        zero_off.extend_from_slice(&10u32.to_le_bytes());
        zero_off.push(0x10);
        zero_off.push(b'A');
        zero_off.extend_from_slice(&0u16.to_le_bytes()); // offset 0 is invalid
        assert!(matches!(
            lz4_decompress(&zero_off),
            Err(AssetError::PayloadOutOfBounds { .. })
        ));
    }

    #[test]
    fn mrkpak_extract_rejects_overflowing_offset_plus_stored_bytes() {
        let id = StableId::from_path("meshes/overflow_entry.mrk");
        let mut builder = MrkPackBuilder::new();
        builder.add_asset(id, vec![1, 2, 3, 4], false);
        let mut pak = builder.build();
        // TOC entry 0 starts at byte 64: [0..16] id, [16..24] offset, [24..32] stored_bytes.
        pak[80..88].copy_from_slice(&u64::MAX.to_le_bytes());
        pak[88..96].copy_from_slice(&1u64.to_le_bytes());

        let archive = MrkPackArchive::open(&pak).unwrap();
        assert_eq!(
            archive.extract(id),
            Err(AssetError::PayloadOutOfBounds {
                offset: u64::MAX,
                len: 1,
                file_len: pak.len(),
            })
        );
    }
}
