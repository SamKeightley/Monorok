//! Clean-room PNG (RFC 2083 + RFC 1950/1951 zlib/DEFLATE) decoder/encoder, box-filtered mipmap
//! pyramid generator, and GPU `BC7` Mode 6 128-bit RGBA8 block compressor (`AST-001`, `AST-003`).

use crate::AssetError;

const PNG_SIG: [u8; 8] = [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
/// Maximum decoded edge length. Rejected before any image-sized allocation.
const PNG_MAX_EDGE: u32 = 8192;
const PNG_MAX_BYTES: usize = 8192 * 8192 * 4;
const BC7_WEIGHTS_4BIT: [u32; 16] = [0, 4, 9, 13, 17, 21, 26, 30, 34, 38, 43, 47, 51, 55, 60, 64];

/// Decoded 8-bit RGBA image level (`AST-001`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DecodedRgba8Image {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

// ============================================================================
// CRC-32 & Adler-32 Checksums + RFC 1950/1951 Zlib/DEFLATE Bitstream Decoder
// ============================================================================

/// Precomputed 256-entry IEEE 802.3 reflected CRC-32 (`0xEDB88320`) lookup table for PNG chunks.
const PNG_CRC32_LUT: [u32; 256] = {
    let mut table = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut crc = i as u32;
        let mut bit = 0;
        while bit < 8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
            bit += 1;
        }
        table[i] = crc;
        i += 1;
    }
    table
};

fn crc32_png(chunk_type: [u8; 4], data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in chunk_type.iter().chain(data.iter()) {
        let idx = ((crc as u8) ^ b) as usize;
        crc = (crc >> 8) ^ PNG_CRC32_LUT[idx];
    }
    !crc
}

fn adler32(data: &[u8]) -> u32 {
    let mut s1 = 1u32;
    let mut s2 = 0u32;
    for &b in data {
        s1 = (s1 + u32::from(b)) % 65_521;
        s2 = (s2 + s1) % 65_521;
    }
    (s2 << 16) | s1
}

struct BitReader<'a> {
    data: &'a [u8],
    byte_pos: usize,
    bit_pos: u8,
}

impl<'a> BitReader<'a> {
    const fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            byte_pos: 0,
            bit_pos: 0,
        }
    }

    fn read_bits(&mut self, count: u8) -> Option<u32> {
        let mut out = 0u32;
        for i in 0..count {
            let b = *self.data.get(self.byte_pos)?;
            let bit = u32::from((b >> self.bit_pos) & 1);
            out |= bit << i;
            self.bit_pos += 1;
            if self.bit_pos == 8 {
                self.bit_pos = 0;
                self.byte_pos += 1;
            }
        }
        Some(out)
    }

    fn align_byte(&mut self) {
        if self.bit_pos != 0 {
            self.bit_pos = 0;
            self.byte_pos += 1;
        }
    }

    fn read_bytes_aligned(&mut self, len: usize) -> Option<&'a [u8]> {
        self.align_byte();
        let end = self.byte_pos.checked_add(len)?;
        let s = self.data.get(self.byte_pos..end)?;
        self.byte_pos = end;
        Some(s)
    }
}

struct HuffmanTree {
    counts: [u16; 16],
    symbols: Vec<u16>,
}

impl HuffmanTree {
    fn from_lengths(lengths: &[u8]) -> Option<Self> {
        let mut counts = [0u16; 16];
        for &len in lengths {
            if usize::from(len) >= counts.len() {
                return None;
            }
            if len > 0 {
                counts[usize::from(len)] += 1;
            }
        }
        let mut offsets = [0usize; 16];
        let mut total = 0usize;
        for bits in 1..16 {
            offsets[bits] = total;
            total += usize::from(counts[bits]);
        }
        let mut symbols = vec![0u16; total];
        for (sym, &len) in lengths.iter().enumerate() {
            if len > 0 {
                let slot = offsets[usize::from(len)];
                symbols[slot] = sym as u16;
                offsets[usize::from(len)] += 1;
            }
        }
        Some(Self { counts, symbols })
    }

    fn decode(&self, bits: &mut BitReader<'_>) -> Option<u16> {
        let mut code = 0i32;
        let mut first = 0i32;
        let mut index = 0usize;
        for len in 1..16 {
            code |= bits.read_bits(1)? as i32;
            let count = i32::from(self.counts[len]);
            if code - count < first {
                return self.symbols.get(index + (code - first) as usize).copied();
            }
            index += count as usize;
            first = (first + count) << 1;
            code <<= 1;
        }
        None
    }
}

fn fixed_trees() -> Option<(HuffmanTree, HuffmanTree)> {
    let mut lit_lengths = [0u8; 288];
    lit_lengths[0..144].fill(8);
    lit_lengths[144..256].fill(9);
    lit_lengths[256..280].fill(7);
    lit_lengths[280..288].fill(8);
    let dist_lengths = [5u8; 32];
    Some((
        HuffmanTree::from_lengths(&lit_lengths)?,
        HuffmanTree::from_lengths(&dist_lengths)?,
    ))
}

fn dynamic_trees(bits: &mut BitReader<'_>) -> Option<(HuffmanTree, HuffmanTree)> {
    let hlit = bits.read_bits(5)? as usize + 257;
    let hdist = bits.read_bits(5)? as usize + 1;
    let hclen = bits.read_bits(4)? as usize + 4;
    let order = [
        16usize, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
    ];
    let mut cl_lens = [0u8; 19];
    for i in 0..hclen {
        cl_lens[order[i]] = bits.read_bits(3)? as u8;
    }
    let cl_tree = HuffmanTree::from_lengths(&cl_lens)?;
    let mut lengths = Vec::with_capacity(hlit + hdist);
    while lengths.len() < hlit + hdist {
        let sym = cl_tree.decode(bits)?;
        match sym {
            0..=15 => lengths.push(sym as u8),
            16 => {
                let prev = *lengths.last()?;
                let rep = bits.read_bits(2)? as usize + 3;
                lengths.resize(lengths.len() + rep, prev);
            }
            17 => {
                let rep = bits.read_bits(3)? as usize + 3;
                lengths.resize(lengths.len() + rep, 0);
            }
            18 => {
                let rep = bits.read_bits(7)? as usize + 11;
                lengths.resize(lengths.len() + rep, 0);
            }
            _ => return None,
        }
    }
    if lengths.len() < hlit + hdist {
        return None;
    }
    Some((
        HuffmanTree::from_lengths(&lengths[..hlit])?,
        HuffmanTree::from_lengths(&lengths[hlit..hlit + hdist])?,
    ))
}

fn push_budget(out: &mut Vec<u8>, byte: u8, budget: usize) -> Option<()> {
    if out.len() >= budget {
        return None;
    }
    out.push(byte);
    Some(())
}

fn decode_huffman_block(
    bits: &mut BitReader<'_>,
    lit_tree: &HuffmanTree,
    dist_tree: &HuffmanTree,
    out: &mut Vec<u8>,
    budget: usize,
) -> Option<()> {
    const LEN_BASE: [usize; 29] = [
        3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115,
        131, 163, 195, 227, 258,
    ];
    const LEN_EXTRA: [u8; 29] = [
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
    ];
    const DIST_BASE: [usize; 30] = [
        1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
        2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
    ];
    const DIST_EXTRA: [u8; 30] = [
        0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12,
        13, 13,
    ];

    loop {
        let sym = lit_tree.decode(bits)?;
        match sym.cmp(&256) {
            std::cmp::Ordering::Less => push_budget(out, sym as u8, budget)?,
            std::cmp::Ordering::Equal => return Some(()),
            std::cmp::Ordering::Greater => {
                let l_idx = (sym as usize).checked_sub(257)?;
                let length =
                    *LEN_BASE.get(l_idx)? + bits.read_bits(*LEN_EXTRA.get(l_idx)?)? as usize;
                let d_sym = dist_tree.decode(bits)? as usize;
                let dist =
                    *DIST_BASE.get(d_sym)? + bits.read_bits(*DIST_EXTRA.get(d_sym)?)? as usize;
                if dist == 0 || dist > out.len() || out.len().saturating_add(length) > budget {
                    return None;
                }
                for _ in 0..length {
                    let b = out[out.len() - dist];
                    push_budget(out, b, budget)?;
                }
            }
        }
    }
}

fn inflate_zlib(zlib: &[u8], budget: usize) -> Option<Vec<u8>> {
    if zlib.len() < 6 {
        return None;
    }
    let cmf = zlib[0];
    let flg = zlib[1];
    if (cmf & 0x0F) != 8 || ((u16::from(cmf) * 256 + u16::from(flg)) % 31) != 0 {
        return None;
    }
    let start = if (flg & 0x20) != 0 { 6 } else { 2 };
    if zlib.len() < start + 4 {
        return None;
    }
    let deflate_stream = &zlib[start..zlib.len() - 4];
    let expected_adler = u32::from_be_bytes([
        zlib[zlib.len() - 4],
        zlib[zlib.len() - 3],
        zlib[zlib.len() - 2],
        zlib[zlib.len() - 1],
    ]);

    let mut bits = BitReader::new(deflate_stream);
    let mut out = Vec::new();
    loop {
        let bfinal = bits.read_bits(1)?;
        let btype = bits.read_bits(2)?;
        match btype {
            0 => {
                let hdr = bits.read_bytes_aligned(4)?;
                let len = u16::from_le_bytes([hdr[0], hdr[1]]);
                let nlen = u16::from_le_bytes([hdr[2], hdr[3]]);
                if len != !nlen {
                    return None;
                }
                if out.len().saturating_add(usize::from(len)) > budget {
                    return None;
                }
                let raw = bits.read_bytes_aligned(usize::from(len))?;
                out.extend_from_slice(raw);
            }
            1 => {
                let (lt, dt) = fixed_trees()?;
                decode_huffman_block(&mut bits, &lt, &dt, &mut out, budget)?;
            }
            2 => {
                let (lt, dt) = dynamic_trees(&mut bits)?;
                decode_huffman_block(&mut bits, &lt, &dt, &mut out, budget)?;
            }
            _ => return None,
        }
        if bfinal == 1 {
            break;
        }
    }

    if adler32(&out) != expected_adler {
        return None;
    }
    Some(out)
}

fn paeth_predictor(a: u8, b: u8, c: u8) -> u8 {
    let p = i32::from(a) + i32::from(b) - i32::from(c);
    let pa = (p - i32::from(a)).abs();
    let pb = (p - i32::from(b)).abs();
    let pc = (p - i32::from(c)).abs();
    if pa <= pb && pa <= pc {
        a
    } else if pb <= pc {
        b
    } else {
        c
    }
}

/// Decodes an 8-bit Grayscale, RGB, or RGBA `.png` image into RGBA8 bytes (`AST-001`).
///
/// # Errors
/// Returns [`AssetError`] if PNG signature, chunk bounds, DEFLATE stream, or filter bytes are invalid.
#[allow(clippy::too_many_lines)]
pub fn decode_png_to_rgba8(png: &[u8]) -> Result<DecodedRgba8Image, AssetError> {
    if png.len() < 33 {
        return Err(AssetError::TruncatedHeader {
            actual_bytes: png.len(),
        });
    }
    if png[0..8] != PNG_SIG {
        return Err(AssetError::InvalidMagic {
            found: [png[0], png[1], png[2], png[3]],
        });
    }

    let mut cursor = 8usize;
    let mut width = 0u32;
    let mut height = 0u32;
    let mut color_type = 6u8;
    let mut idat = Vec::new();

    while cursor + 12 <= png.len() {
        let len = u32::from_be_bytes([
            png[cursor],
            png[cursor + 1],
            png[cursor + 2],
            png[cursor + 3],
        ]) as usize;
        let kind: [u8; 4] = [
            png[cursor + 4],
            png[cursor + 5],
            png[cursor + 6],
            png[cursor + 7],
        ];
        let body_start = cursor + 8;
        let body_end = body_start
            .checked_add(len)
            .ok_or(AssetError::PayloadOutOfBounds {
                offset: body_start as u64,
                len: len as u64,
                file_len: png.len(),
            })?;
        if body_end + 4 > png.len() {
            return Err(AssetError::PayloadOutOfBounds {
                offset: body_start as u64,
                len: (len + 4) as u64,
                file_len: png.len(),
            });
        }
        let body = &png[body_start..body_end];
        let stored_crc = u32::from_be_bytes([
            png[body_end],
            png[body_end + 1],
            png[body_end + 2],
            png[body_end + 3],
        ]);
        if crc32_png(kind, body) != stored_crc {
            return Err(AssetError::ChecksumMismatch {
                expected: u64::from(stored_crc),
                actual: u64::from(crc32_png(kind, body)),
            });
        }
        if &kind == b"IHDR" && body.len() >= 13 {
            width = u32::from_be_bytes([body[0], body[1], body[2], body[3]]);
            height = u32::from_be_bytes([body[4], body[5], body[6], body[7]]);
            let bit_depth = body[8];
            color_type = body[9];
            let compression_method = body[10];
            let filter_method = body[11];
            let interlace_method = body[12];
            if bit_depth != 8 || !matches!(color_type, 0 | 2 | 6) {
                return Err(AssetError::UnsupportedVersion {
                    found: u32::from(bit_depth) * 100 + u32::from(color_type),
                });
            }
            if compression_method != 0 || filter_method != 0 {
                return Err(AssetError::UnsupportedCodec {
                    codec: "PNG",
                    detail: "unsupported PNG compression or filter method in IHDR",
                });
            }
            if interlace_method != 0 {
                return Err(AssetError::UnsupportedCodec {
                    codec: "PNG",
                    detail:
                        "interlaced PNG (Adam7) is not supported; re-export as non-interlaced PNG",
                });
            }
        } else if &kind == b"IDAT" {
            idat.extend_from_slice(body);
        } else if &kind == b"IEND" {
            break;
        }
        cursor = body_end + 4;
    }

    if width == 0 || height == 0 || width > PNG_MAX_EDGE || height > PNG_MAX_EDGE {
        return Err(AssetError::PayloadOutOfBounds {
            offset: 0,
            len: u64::from(width) * u64::from(height),
            file_len: png.len(),
        });
    }
    let bpp: usize = match color_type {
        0 => 1,
        2 => 3,
        _ => 4,
    };
    let stride = (width as usize)
        .checked_mul(bpp)
        .ok_or(AssetError::PayloadOutOfBounds {
            offset: 0,
            len: u64::from(width),
            file_len: png.len(),
        })?;
    let expected_raw = (height as usize)
        .checked_mul(stride.saturating_add(1))
        .ok_or(AssetError::PayloadOutOfBounds {
            offset: 0,
            len: u64::from(height),
            file_len: png.len(),
        })?;
    let rgba_bytes = (height as usize)
        .checked_mul(width as usize)
        .and_then(|px| px.checked_mul(4))
        .ok_or(AssetError::PayloadOutOfBounds {
            offset: 0,
            len: u64::from(width) * u64::from(height),
            file_len: png.len(),
        })?;
    if expected_raw > PNG_MAX_BYTES || rgba_bytes > PNG_MAX_BYTES {
        return Err(AssetError::PayloadOutOfBounds {
            offset: 0,
            len: expected_raw as u64,
            file_len: PNG_MAX_BYTES,
        });
    }
    let raw = inflate_zlib(&idat, expected_raw).ok_or(AssetError::ChecksumMismatch {
        expected: 1,
        actual: 0,
    })?;
    if raw.len() < expected_raw {
        return Err(AssetError::PayloadOutOfBounds {
            offset: 0,
            len: expected_raw as u64,
            file_len: raw.len(),
        });
    }

    let mut recon = vec![0u8; (height as usize) * stride];
    for y in 0..(height as usize) {
        let filter = raw[y * (1 + stride)];
        let src_row = &raw[y * (1 + stride) + 1..(y + 1) * (1 + stride)];
        for x in 0..stride {
            let a = if x >= bpp {
                recon[y * stride + x - bpp]
            } else {
                0
            };
            let b = if y > 0 {
                recon[(y - 1) * stride + x]
            } else {
                0
            };
            let c = if y > 0 && x >= bpp {
                recon[(y - 1) * stride + x - bpp]
            } else {
                0
            };
            let pred = match filter {
                0 => 0,
                1 => a,
                2 => b,
                3 => u8::midpoint(a, b),
                4 => paeth_predictor(a, b, c),
                _ => {
                    return Err(AssetError::UnsupportedVersion {
                        found: u32::from(filter),
                    })
                }
            };
            recon[y * stride + x] = src_row[x].wrapping_add(pred);
        }
    }

    let pixel_count = (width as usize) * (height as usize);
    let mut rgba = Vec::with_capacity(pixel_count * 4);
    match color_type {
        0 => {
            for &g in &recon {
                rgba.extend_from_slice(&[g, g, g, 255]);
            }
        }
        2 => {
            for rgb in recon.chunks_exact(3) {
                rgba.extend_from_slice(&[rgb[0], rgb[1], rgb[2], 255]);
            }
        }
        _ => rgba.extend_from_slice(&recon),
    }

    Ok(DecodedRgba8Image {
        width,
        height,
        rgba,
    })
}

fn write_png_chunk(out: &mut Vec<u8>, chunk_type: [u8; 4], body: &[u8]) {
    out.extend_from_slice(&(body.len() as u32).to_be_bytes());
    out.extend_from_slice(&chunk_type);
    out.extend_from_slice(body);
    out.extend_from_slice(&crc32_png(chunk_type, body).to_be_bytes());
}

/// Encodes an 8-bit RGBA image into a valid `.png` binary container.
///
/// # Errors
/// Returns [`AssetError::PayloadOutOfBounds`] if `rgba.len() < width * height * 4`.
pub fn encode_rgba8_to_png(width: u32, height: u32, rgba: &[u8]) -> Result<Vec<u8>, AssetError> {
    let needed = (width as usize) * (height as usize) * 4;
    if rgba.len() < needed || width == 0 || height == 0 {
        return Err(AssetError::PayloadOutOfBounds {
            offset: 0,
            len: needed as u64,
            file_len: rgba.len(),
        });
    }
    let row_bytes = (width as usize) * 4;
    let mut raw_scanlines = Vec::with_capacity((height as usize) * (1 + row_bytes));
    for y in 0..(height as usize) {
        raw_scanlines.push(0u8); // Filter 0 (None)
        raw_scanlines.extend_from_slice(&rgba[y * row_bytes..(y + 1) * row_bytes]);
    }

    // Wrap scanlines in RFC 1950 zlib stream using stored DEFLATE blocks (`<= 65535` bytes each).
    let mut zlib = Vec::with_capacity(raw_scanlines.len() + 32);
    zlib.extend_from_slice(&[0x78, 0x01]);
    let chunks: Vec<&[u8]> = raw_scanlines.chunks(65_535).collect();
    for (idx, chunk) in chunks.iter().enumerate() {
        let is_last = u8::from(idx + 1 == chunks.len());
        zlib.push(is_last);
        let len = chunk.len() as u16;
        let nlen = !len;
        zlib.extend_from_slice(&len.to_le_bytes());
        zlib.extend_from_slice(&nlen.to_le_bytes());
        zlib.extend_from_slice(chunk);
    }
    zlib.extend_from_slice(&adler32(&raw_scanlines).to_be_bytes());

    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&width.to_be_bytes());
    ihdr.extend_from_slice(&height.to_be_bytes());
    ihdr.extend_from_slice(&[8, 6, 0, 0, 0]);

    let mut png = Vec::with_capacity(64 + zlib.len());
    png.extend_from_slice(&PNG_SIG);
    write_png_chunk(&mut png, *b"IHDR", &ihdr);
    write_png_chunk(&mut png, *b"IDAT", &zlib);
    write_png_chunk(&mut png, *b"IEND", &[]);
    Ok(png)
}

// ============================================================================
// Box-Filtered Mipmap Chain & GPU `BC7` Mode 6 Block Compression (`AST-003`)
// ============================================================================

/// Generates a full mipmap chain from `(width, height)` down to `1x1` (`AST-003`).
///
/// # Errors
/// Returns [`AssetError::PayloadOutOfBounds`] if `rgba` is smaller than `width * height * 4`.
pub fn generate_rgba8_mip_chain(
    width: u32,
    height: u32,
    rgba: &[u8],
) -> Result<Vec<DecodedRgba8Image>, AssetError> {
    let needed = (width as usize) * (height as usize) * 4;
    if width == 0 || height == 0 || rgba.len() < needed {
        return Err(AssetError::PayloadOutOfBounds {
            offset: 0,
            len: needed as u64,
            file_len: rgba.len(),
        });
    }
    let mut mips = vec![DecodedRgba8Image {
        width,
        height,
        rgba: rgba[..needed].to_vec(),
    }];

    while let Some(prev) = mips.last() {
        if prev.width <= 1 && prev.height <= 1 {
            break;
        }
        let nw = (prev.width / 2).max(1);
        let nh = (prev.height / 2).max(1);
        let mut next_rgba = vec![0u8; (nw as usize) * (nh as usize) * 4];

        for y in 0..nh {
            for x in 0..nw {
                let mut sum = [0u32; 4];
                for dy in 0..2u32 {
                    for dx in 0..2u32 {
                        let sx = (x * 2 + dx).min(prev.width - 1) as usize;
                        let sy = (y * 2 + dy).min(prev.height - 1) as usize;
                        let off = (sy * (prev.width as usize) + sx) * 4;
                        for c in 0..4 {
                            sum[c] += u32::from(prev.rgba[off + c]);
                        }
                    }
                }
                let dst = ((y * nw + x) as usize) * 4;
                for c in 0..4 {
                    next_rgba[dst + c] = ((sum[c] + 2) / 4) as u8;
                }
            }
        }
        mips.push(DecodedRgba8Image {
            width: nw,
            height: nh,
            rgba: next_rgba,
        });
    }
    Ok(mips)
}

const BC7_PARALLEL_BLOCK_THRESHOLD: usize = 256;

#[inline]
fn compress_bc7_mode6_block(width: u32, height: u32, rgba: &[u8], bx: u32, by: u32) -> [u8; 16] {
    let mut min_c = [255u8; 4];
    let mut max_c = [0u8; 4];
    let mut texels = [[0u8; 4]; 16];

    for ly in 0..4u32 {
        for lx in 0..4u32 {
            let px = (bx * 4 + lx).min(width.saturating_sub(1)) as usize;
            let py = (by * 4 + ly).min(height.saturating_sub(1)) as usize;
            let off = (py * (width as usize) + px) * 4;
            let t = [rgba[off], rgba[off + 1], rgba[off + 2], rgba[off + 3]];
            for c in 0..4 {
                min_c[c] = min_c[c].min(t[c]);
                max_c[c] = max_c[c].max(t[c]);
            }
            texels[(ly * 4 + lx) as usize] = t;
        }
    }

    let mut e0 = min_c;
    let mut e1 = max_c;
    let mut indices = [0u8; 16];
    let span_sq: i32 = (0..4)
        .map(|c| {
            let d = i32::from(e1[c]) - i32::from(e0[c]);
            d * d
        })
        .sum();

    for (ti, px) in texels.iter().enumerate() {
        if span_sq == 0 {
            indices[ti] = 0;
        } else {
            let dot: i32 = (0..4)
                .map(|c| {
                    (i32::from(px[c]) - i32::from(e0[c])) * (i32::from(e1[c]) - i32::from(e0[c]))
                })
                .sum();
            let idx = ((dot * 15 + span_sq / 2) / span_sq).clamp(0, 15) as u8;
            indices[ti] = idx;
        }
    }

    // BC7 Mode 6 anchor texel 0 suppresses its MSB (`idx0 < 8`). Swap endpoints if `idx0 >= 8`.
    if indices[0] >= 8 {
        std::mem::swap(&mut e0, &mut e1);
        for idx in &mut indices {
            *idx = 15 - *idx;
        }
    }

    let p0 = u128::from(e0[0] & 1);
    let p1 = u128::from(e1[0] & 1);

    let mut bits: u128 = 1u128 << 6; // Mode 6: six 0s followed by 1 at bit 6
    let mut shift = 7u32;
    for c in 0..4 {
        bits |= u128::from(e0[c] >> 1) << shift;
        shift += 7;
        bits |= u128::from(e1[c] >> 1) << shift;
        shift += 7;
    }
    bits |= p0 << shift;
    bits |= p1 << (shift + 1);
    shift += 2; // shift == 65

    bits |= u128::from(indices[0] & 0x7) << shift;
    shift += 3; // shift == 68
    for &idx in &indices[1..] {
        bits |= u128::from(idx & 0xF) << shift;
        shift += 4;
    }
    debug_assert_eq!(shift, 128);
    bits.to_le_bytes()
}

/// Compresses an RGBA8 image into 16-byte GPU `BC7` Mode 6 (`VK_FORMAT_BC7_UNORM_BLOCK`) blocks
/// (`AST-003`), automatically parallelizing across [`monorok_core::JobPool`] for textures with
/// `>= 256` blocks deterministically.
///
/// # Errors
/// Returns [`AssetError::PayloadOutOfBounds`] if `rgba.len() < width * height * 4`.
pub fn compress_rgba8_to_bc7_mode6(
    width: u32,
    height: u32,
    rgba: &[u8],
) -> Result<Vec<u8>, AssetError> {
    let blocks_x = width.div_ceil(4) as usize;
    let blocks_y = height.div_ceil(4) as usize;
    if blocks_x.saturating_mul(blocks_y) >= BC7_PARALLEL_BLOCK_THRESHOLD {
        let pool = monorok_core::JobPool::default();
        return compress_rgba8_to_bc7_mode6_parallel(width, height, rgba, &pool);
    }
    let needed = (width as usize) * (height as usize) * 4;
    if rgba.len() < needed {
        return Err(AssetError::PayloadOutOfBounds {
            offset: 0,
            len: needed as u64,
            file_len: rgba.len(),
        });
    }
    let mut out = Vec::with_capacity(blocks_x * blocks_y * 16);
    for by in 0..(blocks_y as u32) {
        for bx in 0..(blocks_x as u32) {
            out.extend_from_slice(&compress_bc7_mode6_block(width, height, rgba, bx, by));
        }
    }
    Ok(out)
}

/// Deterministic parallel `BC7` Mode 6 block compressor dispatching block rows across `pool` (`AST-003`, `DET-004`).
///
/// # Errors
/// Returns [`AssetError::PayloadOutOfBounds`] if `rgba.len() < width * height * 4`.
pub fn compress_rgba8_to_bc7_mode6_parallel(
    width: u32,
    height: u32,
    rgba: &[u8],
    pool: &monorok_core::JobPool,
) -> Result<Vec<u8>, AssetError> {
    let needed = (width as usize) * (height as usize) * 4;
    if rgba.len() < needed {
        return Err(AssetError::PayloadOutOfBounds {
            offset: 0,
            len: needed as u64,
            file_len: rgba.len(),
        });
    }
    let blocks_x = width.div_ceil(4);
    let blocks_y = height.div_ceil(4);
    let total_blocks = (blocks_x as usize) * (blocks_y as usize);
    if total_blocks < BC7_PARALLEL_BLOCK_THRESHOLD || pool.worker_count() <= 1 || blocks_y < 4 {
        let mut out = Vec::with_capacity(total_blocks * 16);
        for by in 0..blocks_y {
            for bx in 0..blocks_x {
                out.extend_from_slice(&compress_bc7_mode6_block(width, height, rgba, bx, by));
            }
        }
        return Ok(out);
    }

    let rows: Vec<u32> = (0..blocks_y).collect();
    let chunk_rows = ((blocks_y as usize) / (pool.worker_count() * 2)).clamp(1, 16);
    let row_chunks = pool.parallel_map_deterministic(&rows, chunk_rows, |_, &by| {
        let mut row_bytes = Vec::with_capacity((blocks_x as usize) * 16);
        for bx in 0..blocks_x {
            row_bytes.extend_from_slice(&compress_bc7_mode6_block(width, height, rgba, bx, by));
        }
        row_bytes
    });
    let mut out = Vec::with_capacity(total_blocks * 16);
    for row in row_chunks {
        out.extend_from_slice(&row);
    }
    Ok(out)
}

/// Decodes a single 16-byte `BC7` Mode 6 block back into `16` RGBA8 texels for quality verification.
#[must_use]
pub fn decode_bc7_mode6_block(block: &[u8; 16]) -> [[u8; 4]; 16] {
    let bits = u128::from_le_bytes(*block);
    let mut shift = 7u32;
    let mut c0 = [0u8; 4];
    let mut c1 = [0u8; 4];
    for c in 0..4 {
        c0[c] = ((bits >> shift) & 0x7F) as u8;
        shift += 7;
        c1[c] = ((bits >> shift) & 0x7F) as u8;
        shift += 7;
    }
    let p0 = ((bits >> shift) & 1) as u8;
    let p1 = ((bits >> (shift + 1)) & 1) as u8;
    shift += 2;

    for c in 0..4 {
        c0[c] = (c0[c] << 1) | p0;
        c1[c] = (c1[c] << 1) | p1;
    }

    let mut indices = [0usize; 16];
    indices[0] = ((bits >> shift) & 0x7) as usize;
    shift += 3;
    for slot in &mut indices[1..] {
        *slot = ((bits >> shift) & 0xF) as usize;
        shift += 4;
    }

    let mut out = [[0u8; 4]; 16];
    for (ti, &idx) in indices.iter().enumerate() {
        let w = BC7_WEIGHTS_4BIT[idx];
        for c in 0..4 {
            let v = ((64 - w) * u32::from(c0[c]) + w * u32::from(c1[c]) + 32) >> 6;
            out[ti][c] = v as u8;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn png_rejects_a_bad_chunk_crc_and_an_edge_past_the_cap() {
        let mut bad = PNG_SIG.to_vec();
        bad.extend_from_slice(&13u32.to_be_bytes());
        bad.extend_from_slice(b"IHDR");
        bad.extend_from_slice(&[0u8; 13]);
        bad.extend_from_slice(&0u32.to_be_bytes());
        assert!(matches!(
            decode_png_to_rgba8(&bad),
            Err(AssetError::ChecksumMismatch { .. })
        ));

        let mut body = [0u8; 13];
        body[0..4].copy_from_slice(&9000u32.to_be_bytes());
        body[4..8].copy_from_slice(&9000u32.to_be_bytes());
        body[8] = 8;
        body[9] = 6;
        let crc = crc32_png(*b"IHDR", &body);
        let mut huge = PNG_SIG.to_vec();
        huge.extend_from_slice(&13u32.to_be_bytes());
        huge.extend_from_slice(b"IHDR");
        huge.extend_from_slice(&body);
        huge.extend_from_slice(&crc.to_be_bytes());
        assert!(matches!(
            decode_png_to_rgba8(&huge),
            Err(AssetError::PayloadOutOfBounds { .. })
        ));
    }

    #[test]
    fn png_rejects_corrupted_signature_and_truncated_header() {
        let valid = encode_rgba8_to_png(1, 1, &[255, 0, 0, 255]).unwrap();
        let mut bad_first = valid.clone();
        bad_first[0] ^= 0xFF;
        assert!(matches!(
            decode_png_to_rgba8(&bad_first),
            Err(AssetError::InvalidMagic { .. })
        ));

        let mut bad_last = valid;
        bad_last[7] ^= 0xFF;
        assert!(matches!(
            decode_png_to_rgba8(&bad_last),
            Err(AssetError::InvalidMagic { .. })
        ));

        let mut truncated = PNG_SIG.to_vec();
        truncated.resize(32, 0);
        assert!(matches!(
            decode_png_to_rgba8(&truncated),
            Err(AssetError::TruncatedHeader { actual_bytes: 32 })
        ));
    }

    #[test]
    fn png_paeth_predictor_prefers_b_over_c_on_pb_pc_tie() {
        // p = 50 + 20 - 40 = 30 -> pa = 20, pb = 10, pc = 10; RFC 2083 requires `b` when pb == pc.
        assert_eq!(paeth_predictor(50, 20, 40), 20);

        // Also exercise Filter 4 (Paeth) end-to-end on a 2x2 grayscale PNG with the same triple.
        let raw_scanlines = [0u8, 40, 20, 4, 10, 5];
        let mut zlib = Vec::new();
        zlib.extend_from_slice(&[0x78, 0x01, 0x01]);
        let len = raw_scanlines.len() as u16;
        zlib.extend_from_slice(&len.to_le_bytes());
        zlib.extend_from_slice(&(!len).to_le_bytes());
        zlib.extend_from_slice(&raw_scanlines);
        zlib.extend_from_slice(&adler32(&raw_scanlines).to_be_bytes());

        let mut ihdr = Vec::with_capacity(13);
        ihdr.extend_from_slice(&2u32.to_be_bytes());
        ihdr.extend_from_slice(&2u32.to_be_bytes());
        ihdr.extend_from_slice(&[8, 0, 0, 0, 0]);

        let mut png = PNG_SIG.to_vec();
        write_png_chunk(&mut png, *b"IHDR", &ihdr);
        write_png_chunk(&mut png, *b"IDAT", &zlib);
        write_png_chunk(&mut png, *b"IEND", &[]);

        let decoded = decode_png_to_rgba8(&png).unwrap();
        assert_eq!((decoded.width, decoded.height), (2, 2));
        // Pixel (1, 1) has a=50, b=20, c=40 -> pred=20, raw=5 -> reconstructed gray=25.
        assert_eq!(&decoded.rgba[12..16], &[25, 25, 25, 255]);
    }

    #[test]
    fn png_rejects_interlaced_adam7_cleanly() {
        let mut ihdr = Vec::with_capacity(13);
        ihdr.extend_from_slice(&4u32.to_be_bytes());
        ihdr.extend_from_slice(&4u32.to_be_bytes());
        ihdr.extend_from_slice(&[8, 6, 0, 0, 1]); // interlace_method = 1 (Adam7)

        let mut png = PNG_SIG.to_vec();
        write_png_chunk(&mut png, *b"IHDR", &ihdr);
        write_png_chunk(&mut png, *b"IEND", &[]);

        let err = decode_png_to_rgba8(&png).unwrap_err();
        assert!(matches!(
            err,
            AssetError::UnsupportedCodec { codec: "PNG", .. }
        ));
    }

    #[test]
    fn png_crc32_lut_and_parallel_bc7_compression_are_bit_exact() {
        let data = b"Monorok-PNG-CRC32-LUT-Bit-Exact-Verification-Payload";
        let mut ref_crc = 0xFFFF_FFFFu32;
        for &b in b"IDAT".iter().chain(data.iter()) {
            ref_crc ^= u32::from(b);
            for _ in 0..8 {
                let mask = (ref_crc & 1).wrapping_neg();
                ref_crc = (ref_crc >> 1) ^ (0xEDB8_8320 & mask);
            }
        }
        assert_eq!(crc32_png(*b"IDAT", data), !ref_crc);

        // 128×64 texture = 32×16 = 512 blocks (>= 256 threshold, exercises JobPool parallel path).
        let (w, h) = (128u32, 64u32);
        let mut rgba = vec![0u8; (w * h * 4) as usize];
        for y in 0..h {
            for x in 0..w {
                let off = ((y * w + x) * 4) as usize;
                rgba[off] = ((x * 2) & 0xFF) as u8;
                rgba[off + 1] = ((y * 4) & 0xFF) as u8;
                rgba[off + 2] = (((x ^ y) * 3) & 0xFF) as u8;
                rgba[off + 3] = 255 - ((x + y) & 0x7F) as u8;
            }
        }
        let seq = compress_rgba8_to_bc7_mode6_parallel(w, h, &rgba, &monorok_core::JobPool::new(1))
            .expect("seq bc7");
        let par = compress_rgba8_to_bc7_mode6_parallel(w, h, &rgba, &monorok_core::JobPool::new(4))
            .expect("par bc7");
        let auto = compress_rgba8_to_bc7_mode6(w, h, &rgba).expect("auto bc7");
        assert_eq!(seq.len(), 512 * 16);
        assert_eq!(par, seq);
        assert_eq!(auto, seq);
    }
}
