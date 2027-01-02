//! Baseline ITU-T T.81 JPEG (`SOF0` / `DHT` / `DQT` / `SOS` 8x8 FDCT/IDCT) image codec and
//! Xiph `OggS` CRC-32 page container + 4-bit IMA-ADPCM audio stream codec (`AST-001`, `AUD-004`).

use crate::{AssetError, DecodedRgba8Image, DecodedWav};

// ============================================================================
// Baseline JPEG Encoder & Decoder (`AST-001`)
// ============================================================================

const JPEG_MAX_EDGE: u32 = 8192;
const JPEG_MAX_BYTES: usize = 8192 * 8192 * 4;

const ZIGZAG: [usize; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20,
    13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59,
    52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

const STD_LUMA_Q: [u8; 64] = [
    16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55, 14, 13, 16, 24, 40, 57, 69, 56,
    14, 17, 22, 29, 51, 87, 80, 62, 18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113,
    92, 49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99,
];

const STD_CHROMA_Q: [u8; 64] = [
    17, 18, 24, 47, 99, 99, 99, 99, 18, 21, 26, 66, 99, 99, 99, 99, 24, 26, 56, 99, 99, 99, 99, 99,
    47, 66, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99,
];

fn scale_qtable(base: &[u8; 64], quality: u8) -> [u8; 64] {
    let q = u32::from(quality.clamp(1, 100));
    let scale = if q < 50 { 5000 / q } else { 200 - q * 2 };
    let mut out = [1u8; 64];
    for i in 0..64 {
        let v = ((u32::from(base[i]) * scale + 50) / 100).clamp(1, 255);
        out[i] = v as u8;
    }
    out
}

#[derive(Clone)]
struct HuffTable {
    counts: [u8; 16],
    symbols: Vec<u8>,
    enc_code: [u16; 256],
    enc_len: [u8; 256],
    min_code: [i32; 16],
    max_code: [i32; 16],
    val_ptr: [usize; 16],
}

impl Default for HuffTable {
    fn default() -> Self {
        Self {
            counts: [0; 16],
            symbols: Vec::new(),
            enc_code: [0; 256],
            enc_len: [0; 256],
            min_code: [-1; 16],
            max_code: [-1; 16],
            val_ptr: [0; 16],
        }
    }
}

impl HuffTable {
    fn from_counts_and_symbols(counts: [u8; 16], symbols: Vec<u8>) -> Self {
        let mut t = Self {
            counts,
            symbols,
            enc_code: [0; 256],
            enc_len: [0; 256],
            min_code: [-1; 16],
            max_code: [-1; 16],
            val_ptr: [0; 16],
        };
        let mut code = 0u32;
        let mut sym_idx = 0usize;
        for bits in 0..16 {
            let cnt = usize::from(t.counts[bits]);
            if cnt > 0 {
                t.val_ptr[bits] = sym_idx;
                t.min_code[bits] = code as i32;
                for _ in 0..cnt {
                    if let Some(&sym) = t.symbols.get(sym_idx) {
                        t.enc_code[usize::from(sym)] = code as u16;
                        t.enc_len[usize::from(sym)] = (bits + 1) as u8;
                    }
                    code += 1;
                    sym_idx += 1;
                }
                t.max_code[bits] = (code - 1) as i32;
            } else {
                t.max_code[bits] = -1;
            }
            code <<= 1;
        }
        t
    }

    fn canonical_dc() -> Self {
        // 12 categories (0..=11): 3 of len 3 + 9 of len 4 -> Kraft 6/16 + 9/16 = 15/16 < 1.
        let counts = [0, 0, 3, 9, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        let symbols: Vec<u8> = (0..=11).collect();
        Self::from_counts_and_symbols(counts, symbols)
    }

    fn canonical_ac() -> Self {
        // 162 symbols (`0x00`, `0xF0`, and `(run<<4)|size` for run 0..16, size 1..=10):
        // 1 of len 2 + 34 of len 7 + 123 of len 8 + 4 of len 11 -> Kraft 2044/2048 < 1.
        let counts = [0, 1, 0, 0, 0, 0, 34, 123, 0, 0, 4, 0, 0, 0, 0, 0];
        let mut symbols = Vec::with_capacity(162);
        symbols.push(0x00);
        symbols.push(0xF0);
        for run in 0..16u8 {
            for sz in 1..=10u8 {
                symbols.push((run << 4) | sz);
            }
        }
        Self::from_counts_and_symbols(counts, symbols)
    }
}

// Precomputed orthogonal 8×8 Type-II DCT basis `T[u][x] = 0.5 * c_u * cos((2*x + 1) * u * pi / 16)`
// (`c_0 = 1/sqrt(2)`, `c_{1..7} = 1`), eliminating 1,024× `f32::cos()` calls per 8×8 block!
const C0: f32 = 0.353_553_38; // 0.5 * cos(0) / sqrt(2)
const C1: f32 = 0.490_392_63; // 0.5 * cos(1 * pi / 16)
const C2: f32 = 0.461_939_75; // 0.5 * cos(2 * pi / 16)
const C3: f32 = 0.415_734_8; // 0.5 * cos(3 * pi / 16)
const C4: f32 = 0.353_553_38; // 0.5 * cos(4 * pi / 16)
const C5: f32 = 0.277_785_12; // 0.5 * cos(5 * pi / 16)
const C6: f32 = 0.191_341_71; // 0.5 * cos(6 * pi / 16)
const C7: f32 = 0.097_545_16; // 0.5 * cos(7 * pi / 16)

const DCT_BASIS: [[f32; 8]; 8] = [
    [C0, C0, C0, C0, C0, C0, C0, C0],
    [C1, C3, C5, C7, -C7, -C5, -C3, -C1],
    [C2, C6, -C6, -C2, -C2, -C6, C6, C2],
    [C3, -C7, -C1, -C5, C5, C1, C7, -C3],
    [C4, -C4, -C4, C4, C4, -C4, -C4, C4],
    [C5, -C1, C7, C3, -C3, -C7, C1, -C5],
    [C6, -C2, C2, -C6, -C6, C2, -C2, C6],
    [C7, -C5, C3, -C1, C1, -C3, C5, -C7],
];

/// Transpose of [`DCT_BASIS`] (`T^T = T^-1`) for contiguous row-major 1D IDCT dot products.
const IDCT_BASIS: [[f32; 8]; 8] = {
    let mut t = [[0.0f32; 8]; 8];
    let mut r = 0usize;
    while r < 8 {
        let mut c = 0usize;
        while c < 8 {
            t[r][c] = DCT_BASIS[c][r];
            c += 1;
        }
        r += 1;
    }
    t
};

#[inline]
fn dct_1d(s: &[f32; 8]) -> [f32; 8] {
    let mut out = [0.0f32; 8];
    for u in 0..8 {
        let row = &DCT_BASIS[u];
        out[u] = row[0] * s[0]
            + row[1] * s[1]
            + row[2] * s[2]
            + row[3] * s[3]
            + row[4] * s[4]
            + row[5] * s[5]
            + row[6] * s[6]
            + row[7] * s[7];
    }
    out
}

#[inline]
fn idct_1d(f: &[f32; 8]) -> [f32; 8] {
    let mut out = [0.0f32; 8];
    for x in 0..8 {
        let row = &IDCT_BASIS[x];
        out[x] = row[0] * f[0]
            + row[1] * f[1]
            + row[2] * f[2]
            + row[3] * f[3]
            + row[4] * f[4]
            + row[5] * f[5]
            + row[6] * f[6]
            + row[7] * f[7];
    }
    out
}

fn fdct_8x8(block: &[f32; 64]) -> [f32; 64] {
    let mut tmp = [0.0f32; 64];
    for r in 0..8 {
        let base = r * 8;
        let row = [
            block[base],
            block[base + 1],
            block[base + 2],
            block[base + 3],
            block[base + 4],
            block[base + 5],
            block[base + 6],
            block[base + 7],
        ];
        let d = dct_1d(&row);
        tmp[base..base + 8].copy_from_slice(&d);
    }
    let mut out = [0.0f32; 64];
    for c in 0..8 {
        let col = [
            tmp[c],
            tmp[8 + c],
            tmp[16 + c],
            tmp[24 + c],
            tmp[32 + c],
            tmp[40 + c],
            tmp[48 + c],
            tmp[56 + c],
        ];
        let d = dct_1d(&col);
        out[c] = d[0];
        out[8 + c] = d[1];
        out[16 + c] = d[2];
        out[24 + c] = d[3];
        out[32 + c] = d[4];
        out[40 + c] = d[5];
        out[48 + c] = d[6];
        out[56 + c] = d[7];
    }
    out
}

fn idct_8x8(coeffs: &[f32; 64]) -> [f32; 64] {
    let mut tmp = [0.0f32; 64];
    for r in 0..8 {
        let base = r * 8;
        let row = [
            coeffs[base],
            coeffs[base + 1],
            coeffs[base + 2],
            coeffs[base + 3],
            coeffs[base + 4],
            coeffs[base + 5],
            coeffs[base + 6],
            coeffs[base + 7],
        ];
        let d = idct_1d(&row);
        tmp[base..base + 8].copy_from_slice(&d);
    }
    let mut out = [0.0f32; 64];
    for c in 0..8 {
        let col = [
            tmp[c],
            tmp[8 + c],
            tmp[16 + c],
            tmp[24 + c],
            tmp[32 + c],
            tmp[40 + c],
            tmp[48 + c],
            tmp[56 + c],
        ];
        let d = idct_1d(&col);
        out[c] = d[0];
        out[8 + c] = d[1];
        out[16 + c] = d[2];
        out[24 + c] = d[3];
        out[32 + c] = d[4];
        out[40 + c] = d[5];
        out[48 + c] = d[6];
        out[56 + c] = d[7];
    }
    out
}

struct JpegBitWriter {
    bytes: Vec<u8>,
    bit_buf: u32,
    bit_count: u8,
}

impl JpegBitWriter {
    fn new() -> Self {
        Self {
            bytes: Vec::new(),
            bit_buf: 0,
            bit_count: 0,
        }
    }

    fn put_bits(&mut self, val: u16, nbits: u8) {
        if nbits == 0 {
            return;
        }
        let mask = (1u32 << nbits) - 1;
        self.bit_buf = (self.bit_buf << nbits) | (u32::from(val) & mask);
        self.bit_count += nbits;
        while self.bit_count >= 8 {
            self.bit_count -= 8;
            let b = ((self.bit_buf >> self.bit_count) & 0xFF) as u8;
            self.bytes.push(b);
            if b == 0xFF {
                self.bytes.push(0x00);
            }
        }
    }

    fn flush(&mut self) {
        if self.bit_count > 0 {
            let pad = 8 - self.bit_count;
            self.put_bits((1u16 << pad) - 1, pad);
        }
    }
}

fn bit_category(v: i16) -> (u8, u16) {
    if v == 0 {
        return (0, 0);
    }
    let abs_v = v.unsigned_abs();
    let cat = (16 - abs_v.leading_zeros()) as u8;
    let bits = if v > 0 {
        abs_v
    } else {
        abs_v ^ ((1u16 << cat) - 1)
    };
    (cat, bits)
}

fn encode_block(
    bw: &mut JpegBitWriter,
    samples: &[f32; 64],
    qtable_nat: &[u8; 64],
    prev_dc: &mut i16,
    dc_huff: &HuffTable,
    ac_huff: &HuffTable,
) {
    let freq = fdct_8x8(samples);
    let mut zz = [0i16; 64];
    for (zi, &nat) in ZIGZAG.iter().enumerate() {
        let q = f32::from(qtable_nat[nat]);
        zz[zi] = (freq[nat] / q).round().clamp(-1023.0, 1023.0) as i16;
    }

    let diff = (zz[0] - *prev_dc).clamp(-2047, 2047);
    *prev_dc = zz[0];
    let (dc_cat, dc_bits) = bit_category(diff);
    bw.put_bits(
        dc_huff.enc_code[usize::from(dc_cat)],
        dc_huff.enc_len[usize::from(dc_cat)],
    );
    bw.put_bits(dc_bits, dc_cat);

    let mut zero_run = 0u8;
    for &ac in zz.iter().skip(1) {
        if ac == 0 {
            zero_run += 1;
        } else {
            while zero_run >= 16 {
                bw.put_bits(ac_huff.enc_code[0xF0], ac_huff.enc_len[0xF0]);
                zero_run -= 16;
            }
            let (cat, bits) = bit_category(ac.clamp(-1023, 1023));
            let sym = (zero_run << 4) | cat;
            bw.put_bits(
                ac_huff.enc_code[usize::from(sym)],
                ac_huff.enc_len[usize::from(sym)],
            );
            bw.put_bits(bits, cat);
            zero_run = 0;
        }
    }
    if zero_run > 0 {
        bw.put_bits(ac_huff.enc_code[0x00], ac_huff.enc_len[0x00]);
    }
}

fn write_dqt(out: &mut Vec<u8>, id: u8, q_nat: &[u8; 64]) {
    out.extend_from_slice(&[0xFF, 0xDB, 0x00, 67, id]);
    for &nat in &ZIGZAG {
        out.push(q_nat[nat]);
    }
}

fn write_dht(out: &mut Vec<u8>, class_and_id: u8, h: &HuffTable) {
    let len = (3 + 16 + h.symbols.len()) as u16;
    out.extend_from_slice(&[0xFF, 0xC4]);
    out.extend_from_slice(&len.to_be_bytes());
    out.push(class_and_id);
    out.extend_from_slice(&h.counts);
    out.extend_from_slice(&h.symbols);
}

/// Encodes an RGBA8 image into a standards-compliant baseline (`SOF0` 4:4:4) JPEG byte stream (`AST-001`).
///
/// # Errors
/// Returns [`AssetError::PayloadOutOfBounds`] if `rgba` is shorter than `width * height * 4` or dimensions are 0.
pub fn encode_rgba8_to_jpeg(
    width: u32,
    height: u32,
    rgba: &[u8],
    quality: u8,
) -> Result<Vec<u8>, AssetError> {
    let needed = (width as usize) * (height as usize) * 4;
    if width == 0 || height == 0 || rgba.len() < needed {
        return Err(AssetError::PayloadOutOfBounds {
            offset: 0,
            len: needed as u64,
            file_len: rgba.len(),
        });
    }
    let q_luma = scale_qtable(&STD_LUMA_Q, quality);
    let q_chroma = scale_qtable(&STD_CHROMA_Q, quality);
    let dc_huff = HuffTable::canonical_dc();
    let ac_huff = HuffTable::canonical_ac();

    let mut out = Vec::new();
    out.extend_from_slice(&[0xFF, 0xD8]); // SOI
    write_dqt(&mut out, 0, &q_luma);
    write_dqt(&mut out, 1, &q_chroma);

    // SOF0: 8-bit baseline DCT, 3 components (Y=1, Cb=2, Cr=3) with 1x1 sampling (4:4:4).
    out.extend_from_slice(&[0xFF, 0xC0, 0x00, 17, 8]);
    out.extend_from_slice(&(height as u16).to_be_bytes());
    out.extend_from_slice(&(width as u16).to_be_bytes());
    out.extend_from_slice(&[3, 1, 0x11, 0, 2, 0x11, 1, 3, 0x11, 1]);

    write_dht(&mut out, 0x00, &dc_huff);
    write_dht(&mut out, 0x10, &ac_huff);
    write_dht(&mut out, 0x01, &dc_huff);
    write_dht(&mut out, 0x11, &ac_huff);

    // SOS header
    out.extend_from_slice(&[
        0xFF, 0xDA, 0x00, 12, 3, 1, 0x00, 2, 0x11, 3, 0x11, 0x00, 63, 0x00,
    ]);

    let mut bw = JpegBitWriter::new();
    let mut prev_dc = [0i16; 3];
    let blocks_x = width.div_ceil(8);
    let blocks_y = height.div_ceil(8);

    for by in 0..blocks_y {
        for bx in 0..blocks_x {
            let mut y_blk = [0.0f32; 64];
            let mut cb_blk = [0.0f32; 64];
            let mut cr_blk = [0.0f32; 64];
            for ly in 0..8u32 {
                for lx in 0..8u32 {
                    let px = (bx * 8 + lx).min(width - 1) as usize;
                    let py = (by * 8 + ly).min(height - 1) as usize;
                    let off = (py * (width as usize) + px) * 4;
                    let r = f32::from(rgba[off]);
                    let g = f32::from(rgba[off + 1]);
                    let b = f32::from(rgba[off + 2]);
                    let idx = (ly * 8 + lx) as usize;
                    y_blk[idx] = (0.299 * r + 0.587 * g + 0.114 * b) - 128.0;
                    cb_blk[idx] = -0.168_736 * r - 0.331_264 * g + 0.5 * b;
                    cr_blk[idx] = 0.5 * r - 0.418_688 * g - 0.081_312 * b;
                }
            }
            encode_block(
                &mut bw,
                &y_blk,
                &q_luma,
                &mut prev_dc[0],
                &dc_huff,
                &ac_huff,
            );
            encode_block(
                &mut bw,
                &cb_blk,
                &q_chroma,
                &mut prev_dc[1],
                &dc_huff,
                &ac_huff,
            );
            encode_block(
                &mut bw,
                &cr_blk,
                &q_chroma,
                &mut prev_dc[2],
                &dc_huff,
                &ac_huff,
            );
        }
    }
    bw.flush();
    out.extend_from_slice(&bw.bytes);
    out.extend_from_slice(&[0xFF, 0xD9]); // EOI
    Ok(out)
}

struct JpegBitReader<'a> {
    data: &'a [u8],
    pos: usize,
    bit_buf: u32,
    bit_count: u8,
}

impl<'a> JpegBitReader<'a> {
    const fn new(data: &'a [u8], pos: usize) -> Self {
        Self {
            data,
            pos,
            bit_buf: 0,
            bit_count: 0,
        }
    }

    fn next_unstuffed_byte(&mut self) -> Option<u8> {
        let b = *self.data.get(self.pos)?;
        self.pos += 1;
        if b == 0xFF {
            let mut next = *self.data.get(self.pos)?;
            while next == 0xFF {
                self.pos += 1;
                next = *self.data.get(self.pos)?;
            }
            if next == 0x00 {
                self.pos += 1;
                return Some(0xFF);
            }
            // Marker encountered: step back so caller sees end-of-scan / restart.
            self.pos -= 1;
            return None;
        }
        Some(b)
    }

    fn read_bit(&mut self) -> Option<u8> {
        if self.bit_count == 0 {
            let b = self.next_unstuffed_byte()?;
            self.bit_buf = u32::from(b);
            self.bit_count = 8;
        }
        self.bit_count -= 1;
        Some(((self.bit_buf >> self.bit_count) & 1) as u8)
    }

    fn read_bits(&mut self, n: u8) -> Option<u16> {
        let mut val = 0u16;
        for _ in 0..n {
            val = (val << 1) | u16::from(self.read_bit()?);
        }
        Some(val)
    }

    fn decode_huff(&mut self, table: &HuffTable) -> Option<u8> {
        let mut code = 0i32;
        for bits in 0..16 {
            code = (code << 1) | i32::from(self.read_bit()?);
            if table.max_code[bits] >= 0 && code <= table.max_code[bits] {
                let idx = table.val_ptr[bits] + (code - table.min_code[bits]) as usize;
                return table.symbols.get(idx).copied();
            }
        }
        None
    }

    fn align_byte(&mut self) {
        self.bit_count = 0;
        self.bit_buf = 0;
    }
}

fn receive_extend(bits: u16, cat: u8) -> i16 {
    if cat == 0 || cat > 15 {
        return 0;
    }
    let half = 1u16 << (cat - 1);
    if bits >= half {
        bits as i16
    } else {
        (i32::from(bits) - ((1i32 << cat) - 1)) as i16
    }
}

#[derive(Clone, Copy, Default)]
struct JpegComp {
    id: u8,
    h_samp: usize,
    v_samp: usize,
    qt_id: usize,
    dc_tab: usize,
    ac_tab: usize,
}

fn decode_one_8x8(
    br: &mut JpegBitReader<'_>,
    dc_tab: &HuffTable,
    ac_tab: &HuffTable,
    q_zz: &[u16; 64],
    prev_dc: &mut i16,
) -> Option<[f32; 64]> {
    let dc_cat = br.decode_huff(dc_tab)?;
    if dc_cat > 11 {
        return None;
    }
    let dc_bits = br.read_bits(dc_cat)?;
    let diff = receive_extend(dc_bits, dc_cat);
    *prev_dc = prev_dc.wrapping_add(diff);

    let mut nat_coeffs = [0.0f32; 64];
    nat_coeffs[0] = f32::from(*prev_dc) * f32::from(q_zz[0]);

    let mut k = 1usize;
    while k < 64 {
        let sym = br.decode_huff(ac_tab)?;
        if sym == 0x00 {
            break;
        }
        if sym == 0xF0 {
            k += 16;
            continue;
        }
        let run = usize::from(sym >> 4);
        let cat = sym & 0x0F;
        k += run;
        if k >= 64 {
            break;
        }
        let ac_bits = br.read_bits(cat)?;
        let ac_val = receive_extend(ac_bits, cat);
        nat_coeffs[ZIGZAG[k]] = f32::from(ac_val) * f32::from(q_zz[k]);
        k += 1;
    }
    Some(idct_8x8(&nat_coeffs))
}

/// Decodes a baseline (`SOF0`, grayscale / 4:2:0 / 4:4:4) JPEG file into RGBA8 pixels (`AST-001`).
///
/// # Errors
/// Returns [`AssetError`] if markers, quantization/Huffman tables, or entropy data are malformed.
#[allow(clippy::too_many_lines)]
pub fn decode_jpeg_to_rgba8(bytes: &[u8]) -> Result<DecodedRgba8Image, AssetError> {
    if bytes.len() < 4 || bytes[0] != 0xFF || bytes[1] != 0xD8 {
        return Err(AssetError::InvalidMagic {
            found: [
                bytes.first().copied().unwrap_or(0),
                bytes.get(1).copied().unwrap_or(0),
                0,
                0,
            ],
        });
    }

    let mut qtables = [[1u16; 64]; 4];
    let mut dc_tables: [HuffTable; 4] = std::array::from_fn(|_| HuffTable::default());
    let mut ac_tables: [HuffTable; 4] = std::array::from_fn(|_| HuffTable::default());
    let mut comps: Vec<JpegComp> = Vec::new();
    let mut width = 0u32;
    let mut height = 0u32;
    let mut restart_interval = 0usize;
    let mut cursor = 2usize;

    while cursor + 2 <= bytes.len() {
        if bytes[cursor] != 0xFF {
            cursor += 1;
            continue;
        }
        while cursor < bytes.len() && bytes[cursor] == 0xFF {
            cursor += 1;
        }
        if cursor >= bytes.len() {
            break;
        }
        let marker = bytes[cursor];
        cursor += 1;
        if marker == 0xD9 || marker == 0x00 {
            break;
        }
        if (0xD0..=0xD8).contains(&marker) {
            continue;
        }
        if cursor + 2 > bytes.len() {
            return Err(AssetError::TruncatedHeader {
                actual_bytes: bytes.len(),
            });
        }
        let seg_len = u16::from_be_bytes([bytes[cursor], bytes[cursor + 1]]) as usize;
        if seg_len < 2 || cursor + seg_len > bytes.len() {
            return Err(AssetError::PayloadOutOfBounds {
                offset: cursor as u64,
                len: seg_len as u64,
                file_len: bytes.len(),
            });
        }
        let seg = &bytes[cursor + 2..cursor + seg_len];
        cursor += seg_len;

        match marker {
            0xDB => {
                let mut p = 0usize;
                while p < seg.len() {
                    let pq_tq = seg[p];
                    p += 1;
                    let prec = pq_tq >> 4;
                    let tq = usize::from(pq_tq & 0x0F).min(3);
                    if prec == 0 && p + 64 <= seg.len() {
                        for k in 0..64 {
                            qtables[tq][k] = u16::from(seg[p + k]);
                        }
                        p += 64;
                    } else if prec == 1 && p + 128 <= seg.len() {
                        for k in 0..64 {
                            qtables[tq][k] =
                                u16::from_be_bytes([seg[p + k * 2], seg[p + k * 2 + 1]]);
                        }
                        p += 128;
                    } else {
                        break;
                    }
                }
            }
            0xC0 => {
                if seg.len() < 6 {
                    return Err(AssetError::TruncatedHeader {
                        actual_bytes: seg.len(),
                    });
                }
                height = u32::from(u16::from_be_bytes([seg[1], seg[2]]));
                width = u32::from(u16::from_be_bytes([seg[3], seg[4]]));
                if width == 0 || height == 0 || width > JPEG_MAX_EDGE || height > JPEG_MAX_EDGE {
                    return Err(AssetError::PayloadOutOfBounds {
                        offset: 0,
                        len: u64::from(width) * u64::from(height),
                        file_len: bytes.len(),
                    });
                }
                let ncomp = usize::from(seg[5]);
                comps.clear();
                for i in 0..ncomp {
                    let base = 6 + i * 3;
                    if base + 3 <= seg.len() {
                        let hv = seg[base + 1];
                        let h_samp = usize::from(hv >> 4);
                        let v_samp = usize::from(hv & 0x0F);
                        if !(1..=4).contains(&h_samp) || !(1..=4).contains(&v_samp) {
                            return Err(AssetError::PayloadOutOfBounds {
                                offset: base as u64,
                                len: u64::from(hv),
                                file_len: bytes.len(),
                            });
                        }
                        comps.push(JpegComp {
                            id: seg[base],
                            h_samp,
                            v_samp,
                            qt_id: usize::from(seg[base + 2]).min(3),
                            dc_tab: 0,
                            ac_tab: 0,
                        });
                    }
                }
            }
            0xC4 => {
                let mut p = 0usize;
                while p + 17 <= seg.len() {
                    let tc_th = seg[p];
                    let tc = tc_th >> 4;
                    let th = usize::from(tc_th & 0x0F).min(3);
                    let mut counts = [0u8; 16];
                    counts.copy_from_slice(&seg[p + 1..p + 17]);
                    p += 17;
                    let total: usize = counts.iter().map(|&c| usize::from(c)).sum();
                    if p + total > seg.len() {
                        break;
                    }
                    let syms = seg[p..p + total].to_vec();
                    p += total;
                    let table = HuffTable::from_counts_and_symbols(counts, syms);
                    if tc == 0 {
                        dc_tables[th] = table;
                    } else {
                        ac_tables[th] = table;
                    }
                }
            }
            0xDD if seg.len() >= 2 => {
                restart_interval = usize::from(u16::from_be_bytes([seg[0], seg[1]]));
            }
            0xDA => {
                if width == 0 || height == 0 || comps.is_empty() || seg.is_empty() {
                    return Err(AssetError::UnknownAssetKind { raw: 0xFFDA });
                }
                let ns = usize::from(seg[0]);
                for i in 0..ns {
                    let base = 1 + i * 2;
                    if base + 2 <= seg.len() {
                        let cid = seg[base];
                        let td_ta = seg[base + 1];
                        if let Some(c) = comps.iter_mut().find(|c| c.id == cid) {
                            c.dc_tab = usize::from(td_ta >> 4).min(3);
                            c.ac_tab = usize::from(td_ta & 0x0F).min(3);
                        }
                    }
                }

                let max_h = comps.iter().map(|c| c.h_samp).max().unwrap_or(1);
                let max_v = comps.iter().map(|c| c.v_samp).max().unwrap_or(1);
                let mcu_w = max_h * 8;
                let mcu_h = max_v * 8;
                let mcus_x = (width as usize).div_ceil(mcu_w);
                let mcus_y = (height as usize).div_ceil(mcu_h);
                let rgba_len = (width as usize)
                    .checked_mul(height as usize)
                    .and_then(|px| px.checked_mul(4))
                    .filter(|n| *n <= JPEG_MAX_BYTES)
                    .ok_or(AssetError::PayloadOutOfBounds {
                        offset: 0,
                        len: u64::from(width) * u64::from(height),
                        file_len: bytes.len(),
                    })?;

                let mut rgba = vec![255u8; rgba_len];
                let mut br = JpegBitReader::new(bytes, cursor);
                let mut prev_dc = [0i16; 4];
                let mut mcu_counter = 0usize;

                for my in 0..mcus_y {
                    for mx in 0..mcus_x {
                        if restart_interval > 0
                            && mcu_counter > 0
                            && mcu_counter % restart_interval == 0
                        {
                            br.align_byte();
                            if br.pos + 2 <= bytes.len()
                                && bytes[br.pos] == 0xFF
                                && (0xD0..=0xD7).contains(&bytes[br.pos + 1])
                            {
                                br.pos += 2;
                            }
                            prev_dc = [0; 4];
                        }
                        mcu_counter += 1;

                        let mut comp_planes: Vec<Vec<f32>> = Vec::with_capacity(comps.len());
                        for (ci, c) in comps.iter().enumerate() {
                            let cw = c.h_samp * 8;
                            let ch = c.v_samp * 8;
                            let mut plane = vec![0.0f32; cw * ch];
                            for vy in 0..c.v_samp {
                                for hx in 0..c.h_samp {
                                    let blk = decode_one_8x8(
                                        &mut br,
                                        &dc_tables[c.dc_tab],
                                        &ac_tables[c.ac_tab],
                                        &qtables[c.qt_id],
                                        &mut prev_dc[ci.min(3)],
                                    )
                                    .ok_or(AssetError::UnknownAssetKind { raw: 0xDEC0 })?;
                                    for by in 0..8 {
                                        for bx in 0..8 {
                                            plane[(vy * 8 + by) * cw + (hx * 8 + bx)] =
                                                blk[by * 8 + bx];
                                        }
                                    }
                                }
                            }
                            comp_planes.push(plane);
                        }

                        for ly in 0..mcu_h {
                            let py = my * mcu_h + ly;
                            if py >= height as usize {
                                continue;
                            }
                            for lx in 0..mcu_w {
                                let px = mx * mcu_w + lx;
                                if px >= width as usize {
                                    continue;
                                }
                                let sample_c = |ci: usize| -> f32 {
                                    let c = &comps[ci];
                                    let sx = (lx * c.h_samp) / max_h;
                                    let sy = (ly * c.v_samp) / max_v;
                                    comp_planes[ci][sy * (c.h_samp * 8) + sx]
                                };
                                let y = sample_c(0) + 128.0;
                                let (r, g, b) = if comps.len() >= 3 {
                                    let cb = sample_c(1);
                                    let cr = sample_c(2);
                                    (
                                        (y + 1.402 * cr).round().clamp(0.0, 255.0) as u8,
                                        (y - 0.344_136 * cb - 0.714_136 * cr)
                                            .round()
                                            .clamp(0.0, 255.0)
                                            as u8,
                                        (y + 1.772 * cb).round().clamp(0.0, 255.0) as u8,
                                    )
                                } else {
                                    let l = y.round().clamp(0.0, 255.0) as u8;
                                    (l, l, l)
                                };
                                let off = (py * (width as usize) + px) * 4;
                                rgba[off] = r;
                                rgba[off + 1] = g;
                                rgba[off + 2] = b;
                                rgba[off + 3] = 255;
                            }
                        }
                    }
                }
                return Ok(DecodedRgba8Image {
                    width,
                    height,
                    rgba,
                });
            }
            _ => {}
        }
    }

    Err(AssetError::UnknownAssetKind { raw: 0xFFD8 })
}

// ============================================================================
// Xiph `OggS` CRC-32 Container & 4-Bit IMA-ADPCM Audio Stream Codec (`AUD-004`)
// ============================================================================

const IMA_INDEX_TABLE: [i32; 16] = [-1, -1, -1, -1, 2, 4, 6, 8, -1, -1, -1, -1, 2, 4, 6, 8];

const IMA_STEP_TABLE: [i32; 89] = [
    7, 8, 9, 10, 11, 12, 13, 14, 16, 17, 19, 21, 23, 25, 28, 31, 34, 37, 41, 45, 50, 55, 60, 66,
    73, 80, 88, 97, 107, 118, 130, 143, 157, 173, 190, 209, 230, 253, 279, 307, 337, 371, 408, 449,
    494, 544, 598, 658, 724, 796, 876, 963, 1060, 1166, 1282, 1411, 1552, 1707, 1878, 2066, 2272,
    2499, 2749, 3024, 3327, 3660, 4026, 4428, 4871, 5358, 5894, 6484, 7132, 7845, 8630, 9493,
    10442, 11487, 12635, 13899, 15289, 16818, 18500, 20350, 22385, 24623, 27086, 29794, 32767,
];

/// Precomputed 256-entry RFC 3533 `OggS` direct non-reflected CRC-32 (`0x04C11DB7`) lookup table.
const OGG_CRC32_LUT: [u32; 256] = {
    let mut table = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut crc = (i as u32) << 24;
        let mut bit = 0;
        while bit < 8 {
            if (crc & 0x8000_0000) != 0 {
                crc = (crc << 1) ^ 0x04C1_1DB7;
            } else {
                crc <<= 1;
            }
            bit += 1;
        }
        table[i] = crc;
        i += 1;
    }
    table
};

/// Computes the exact RFC 3533 `OggS` direct non-reflected CRC-32 (`0x04C11DB7`) via 256-entry LUT.
#[must_use]
pub fn ogg_crc32(bytes: &[u8]) -> u32 {
    let mut crc = 0u32;
    for &b in bytes {
        let idx = ((crc >> 24) as u8 ^ b) as usize;
        crc = (crc << 8) ^ OGG_CRC32_LUT[idx];
    }
    crc
}

fn append_ogg_page(
    out: &mut Vec<u8>,
    header_type: u8,
    granule_pos: u64,
    serial: u32,
    seq: u32,
    packet: &[u8],
) {
    let mut seg_table = Vec::new();
    let mut rem = packet.len();
    while rem >= 255 {
        seg_table.push(255u8);
        rem -= 255;
    }
    seg_table.push(rem as u8);

    let start = out.len();
    out.extend_from_slice(b"OggS");
    out.push(0); // stream_structure_version = 0
    out.push(header_type);
    out.extend_from_slice(&granule_pos.to_le_bytes());
    out.extend_from_slice(&serial.to_le_bytes());
    out.extend_from_slice(&seq.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes()); // CRC placeholder at start + 22..26
    out.push(seg_table.len() as u8);
    out.extend_from_slice(&seg_table);
    out.extend_from_slice(packet);

    let crc = ogg_crc32(&out[start..]);
    out[start + 22..start + 26].copy_from_slice(&crc.to_le_bytes());
}

fn adpcm_encode_nibble(sample: i32, predictor: &mut i32, step_idx: &mut usize) -> u8 {
    let step = IMA_STEP_TABLE[*step_idx];
    let mut diff = sample - *predictor;
    let mut nib = 0u8;
    if diff < 0 {
        nib = 8;
        diff = -diff;
    }
    let mut vpdiff = step >> 3;
    if diff >= step {
        nib |= 4;
        diff -= step;
        vpdiff += step;
    }
    if diff >= (step >> 1) {
        nib |= 2;
        diff -= step >> 1;
        vpdiff += step >> 1;
    }
    if diff >= (step >> 2) {
        nib |= 1;
        vpdiff += step >> 2;
    }
    if (nib & 8) != 0 {
        *predictor = (*predictor - vpdiff).clamp(-32_768, 32_767);
    } else {
        *predictor = (*predictor + vpdiff).clamp(-32_768, 32_767);
    }
    *step_idx = ((*step_idx as i32) + IMA_INDEX_TABLE[usize::from(nib)]).clamp(0, 88) as usize;
    nib
}

fn adpcm_decode_nibble(nib: u8, predictor: &mut i32, step_idx: &mut usize) -> i16 {
    let step = IMA_STEP_TABLE[*step_idx];
    let mut vpdiff = step >> 3;
    if (nib & 4) != 0 {
        vpdiff += step;
    }
    if (nib & 2) != 0 {
        vpdiff += step >> 1;
    }
    if (nib & 1) != 0 {
        vpdiff += step >> 2;
    }
    if (nib & 8) != 0 {
        *predictor = (*predictor - vpdiff).clamp(-32_768, 32_767);
    } else {
        *predictor = (*predictor + vpdiff).clamp(-32_768, 32_767);
    }
    *step_idx =
        ((*step_idx as i32) + IMA_INDEX_TABLE[usize::from(nib & 0x0F)]).clamp(0, 88) as usize;
    *predictor as i16
}

/// Encodes normalized `[-1.0, 1.0]` PCM samples into an RFC 3533 `OggS` stream containing 4:1
/// compressed IMA-ADPCM audio packets (`AUD-004`, `AST-001`).
#[must_use]
pub fn encode_ogg_adpcm(
    sample_rate_hz: u32,
    channels: u16,
    samples: &[f32],
    serial: u32,
) -> Vec<u8> {
    let ch = channels.clamp(1, 2) as usize;
    let frames = samples.len() / ch;
    let mut out = Vec::new();

    // Packet 0 (BOS = 0x02): OpusHead-compatible identification header with ADPCM codec signature.
    let mut bos = Vec::with_capacity(20);
    bos.extend_from_slice(b"MRKADPCM");
    bos.push(1); // version
    bos.push(ch as u8);
    bos.extend_from_slice(&0u16.to_le_bytes()); // pre-skip
    bos.extend_from_slice(&sample_rate_hz.to_le_bytes());
    bos.extend_from_slice(&(frames as u32).to_le_bytes());
    append_ogg_page(&mut out, 0x02, 0, serial, 0, &bos);

    let mut predictors = [0i32; 2];
    let mut step_indices = [0usize; 2];
    let frames_per_page = 2048usize;
    let mut seq = 1u32;
    let mut frame_cursor = 0usize;

    if frames == 0 {
        append_ogg_page(&mut out, 0x04, 0, serial, seq, &[]);
        return out;
    }

    while frame_cursor < frames {
        let end_frame = (frame_cursor + frames_per_page).min(frames);
        let chunk_frames = end_frame - frame_cursor;
        let is_eos = end_frame == frames;

        let mut pkt = Vec::with_capacity(8 + (chunk_frames * ch).div_ceil(2));
        for c in 0..ch {
            pkt.extend_from_slice(&(predictors[c] as i16).to_le_bytes());
            pkt.push(step_indices[c] as u8);
            pkt.push(0);
        }

        let mut nibbles = Vec::with_capacity(chunk_frames * ch);
        for f in frame_cursor..end_frame {
            for c in 0..ch {
                let pcm = (samples[f * ch + c].clamp(-1.0, 1.0) * 32_767.0).round() as i32;
                nibbles.push(adpcm_encode_nibble(
                    pcm,
                    &mut predictors[c],
                    &mut step_indices[c],
                ));
            }
        }
        for pair in nibbles.chunks(2) {
            let lo = pair[0] & 0x0F;
            let hi = pair.get(1).copied().unwrap_or(0) & 0x0F;
            pkt.push(lo | (hi << 4));
        }

        let hdr_type = if is_eos { 0x04 } else { 0x00 };
        append_ogg_page(&mut out, hdr_type, end_frame as u64, serial, seq, &pkt);
        seq += 1;
        frame_cursor = end_frame;
    }
    out
}

/// Verifies all `OggS` page CRC-32 checksums (`0x04C11DB7`) and decodes compressed audio pages
/// into normalized `[-1.0, 1.0]` PCM samples (`AUD-004`, `AST-001`).
///
/// # Errors
/// Returns [`AssetError`] if `OggS` capture headers, page bounds, or CRC-32 checksums fail.
#[allow(clippy::too_many_lines)]
pub fn decode_ogg_audio(bytes: &[u8]) -> Result<DecodedWav, AssetError> {
    if bytes.len() < 27 {
        return Err(AssetError::TruncatedHeader {
            actual_bytes: bytes.len(),
        });
    }
    let mut cursor = 0usize;
    let mut sample_rate_hz = 48_000u32;
    let mut channels = 1u16;
    let mut expected_frames: Option<usize> = None;
    let mut samples = Vec::new();
    let mut page_idx = 0usize;

    while cursor < bytes.len() {
        if cursor + 27 > bytes.len() {
            return Err(AssetError::TruncatedHeader {
                actual_bytes: bytes.len() - cursor,
            });
        }
        let magic = [
            bytes[cursor],
            bytes[cursor + 1],
            bytes[cursor + 2],
            bytes[cursor + 3],
        ];
        if &magic != b"OggS" {
            return Err(AssetError::InvalidMagic { found: magic });
        }
        let nsegs = usize::from(bytes[cursor + 26]);
        let seg_start = cursor + 27;
        let data_start = seg_start + nsegs;
        if data_start > bytes.len() {
            return Err(AssetError::TruncatedHeader {
                actual_bytes: bytes.len(),
            });
        }
        let payload_len: usize = bytes[seg_start..data_start]
            .iter()
            .map(|&s| usize::from(s))
            .sum();
        let page_end = data_start + payload_len;
        if page_end > bytes.len() {
            return Err(AssetError::PayloadOutOfBounds {
                offset: data_start as u64,
                len: payload_len as u64,
                file_len: bytes.len(),
            });
        }

        let stored_crc = u32::from_le_bytes([
            bytes[cursor + 22],
            bytes[cursor + 23],
            bytes[cursor + 24],
            bytes[cursor + 25],
        ]);
        let mut page_copy = bytes[cursor..page_end].to_vec();
        page_copy[22..26].copy_from_slice(&[0, 0, 0, 0]);
        let actual_crc = ogg_crc32(&page_copy);
        if actual_crc != stored_crc {
            return Err(AssetError::ChecksumMismatch {
                expected: u64::from(stored_crc),
                actual: u64::from(actual_crc),
            });
        }

        let pkt = &bytes[data_start..page_end];
        if page_idx == 0 {
            if pkt.len() >= 8 && &pkt[0..8] == b"OpusHead" {
                return Err(AssetError::UnsupportedCodec {
                    codec: "Ogg/Opus",
                    detail: "OpusHead packets are not supported by the IMA-ADPCM decoder; transcode to WAV PCM16 or Monorok MRKADPCM Ogg",
                });
            }
            if pkt.len() >= 20 && &pkt[0..8] == b"MRKADPCM" {
                channels = u16::from(pkt[9].clamp(1, 2));
                sample_rate_hz = u32::from_le_bytes([pkt[12], pkt[13], pkt[14], pkt[15]]);
                expected_frames =
                    Some(u32::from_le_bytes([pkt[16], pkt[17], pkt[18], pkt[19]]) as usize);
            } else {
                return Err(AssetError::UnknownAssetKind { raw: 0x4F67_6753 });
            }
        } else if !pkt.is_empty() && !pkt.starts_with(b"OpusTags") {
            let ch = channels as usize;
            let hdr_bytes = ch * 4;
            if pkt.len() >= hdr_bytes {
                let mut predictors = [0i32; 2];
                let mut step_indices = [0usize; 2];
                for c in 0..ch {
                    let b = c * 4;
                    predictors[c] = i32::from(i16::from_le_bytes([pkt[b], pkt[b + 1]]));
                    step_indices[c] = usize::from(pkt[b + 2]).min(88);
                }
                let mut chan_turn = 0usize;
                for &packed in &pkt[hdr_bytes..] {
                    for nib in [packed & 0x0F, (packed >> 4) & 0x0F] {
                        if let Some(max_f) = expected_frames {
                            if samples.len() >= max_f * ch {
                                break;
                            }
                        }
                        let pcm16 = adpcm_decode_nibble(
                            nib,
                            &mut predictors[chan_turn],
                            &mut step_indices[chan_turn],
                        );
                        samples.push(f32::from(pcm16) / 32_768.0);
                        chan_turn = (chan_turn + 1) % ch;
                    }
                }
            }
        }

        page_idx += 1;
        cursor = page_end;
    }

    Ok(DecodedWav {
        sample_rate_hz,
        channels,
        samples,
    })
}

#[cfg(test)]
mod jpeg_cap_tests {
    use super::*;

    #[test]
    fn jpeg_rejects_huge_dimensions_and_zero_sampling_factors() {
        let huge = [
            0xFF, 0xD8, 0xFF, 0xC0, 0x00, 0x08, 0x08, 0xFF, 0xFF, 0xFF, 0xFF, 0x00,
        ];
        assert!(matches!(
            decode_jpeg_to_rgba8(&huge),
            Err(AssetError::PayloadOutOfBounds { .. })
        ));
        let bad_samp = [
            0xFF, 0xD8, 0xFF, 0xC0, 0x00, 0x0B, 0x08, 0x00, 0x08, 0x00, 0x08, 0x01, 0x01, 0x00,
            0x00,
        ];
        assert!(matches!(
            decode_jpeg_to_rgba8(&bad_samp),
            Err(AssetError::PayloadOutOfBounds { .. })
        ));
    }

    #[test]
    fn jpeg_rejects_invalid_baseline_dc_category_in_dht() {
        let mut jpg = Vec::new();
        // SOI
        jpg.extend_from_slice(&[0xFF, 0xD8]);
        // SOF0: 8x8, 1 component (id=1, 1x1 sampling, qt=0)
        jpg.extend_from_slice(&[
            0xFF, 0xC0, 0x00, 0x0B, 0x08, 0x00, 0x08, 0x00, 0x08, 0x01, 0x01, 0x11, 0x00,
        ]);
        // DHT: DC table 0 with single 1-bit code mapped to invalid category 17
        jpg.extend_from_slice(&[0xFF, 0xC4, 0x00, 0x14, 0x00]);
        jpg.extend_from_slice(&[1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
        jpg.push(17);
        // SOS: 1 component (id=1, dc=0, ac=0)
        jpg.extend_from_slice(&[0xFF, 0xDA, 0x00, 0x08, 0x01, 0x01, 0x00, 0x00, 0x3F, 0x00]);
        // Entropy data (0 bits select 1-bit code -> dc_cat = 17) + EOI
        jpg.extend_from_slice(&[0x00, 0x00, 0x00, 0x00, 0xFF, 0xD9]);

        assert!(matches!(
            decode_jpeg_to_rgba8(&jpg),
            Err(AssetError::UnknownAssetKind { raw: 0xDEC0 })
        ));
    }

    #[test]
    fn ogg_decoder_rejects_opus_head_cleanly_instead_of_decoding_static() {
        let mut opus_head = Vec::new();
        opus_head.extend_from_slice(b"OpusHead");
        opus_head.push(1); // version
        opus_head.push(2); // channels
        opus_head.extend_from_slice(&3840u16.to_le_bytes()); // pre-skip
        opus_head.extend_from_slice(&48_000u32.to_le_bytes()); // input sample rate
        opus_head.extend_from_slice(&0i16.to_le_bytes()); // output gain
        opus_head.push(0); // channel mapping family
        opus_head.push(0); // pad to 20 bytes

        let mut ogg = Vec::new();
        append_ogg_page(&mut ogg, 0x02, 0, 0x1234_5678, 0, &opus_head);
        append_ogg_page(
            &mut ogg,
            0x04,
            960,
            0x1234_5678,
            1,
            &[0xFC, 0x11, 0x22, 0x33],
        );

        let err = decode_ogg_audio(&ogg).unwrap_err();
        assert!(matches!(
            err,
            AssetError::UnsupportedCodec {
                codec: "Ogg/Opus",
                ..
            }
        ));
        assert!(err.to_string().contains("OpusHead"));
    }

    #[test]
    fn lut_jpeg_dct_idct_round_trip_and_ogg_crc32_lut_are_accurate() {
        // 1. Verify all 64 DCT basis entries against analytic cos((2x+1)*u*pi/16).
        for u in 0..8 {
            let cu = if u == 0 {
                std::f64::consts::FRAC_1_SQRT_2
            } else {
                1.0
            };
            for x in 0..8 {
                let expected =
                    (0.5 * cu * (((2 * x + 1) * u) as f64 * std::f64::consts::PI / 16.0).cos())
                        as f32;
                assert!(
                    (DCT_BASIS[u][x] - expected).abs() < 1e-6,
                    "DCT_BASIS[{u}][{x}]={} expected={expected}",
                    DCT_BASIS[u][x]
                );
                assert_eq!(IDCT_BASIS[x][u], DCT_BASIS[u][x]);
            }
        }

        // 2. Verify 8x8 FDCT -> IDCT round-trip accuracy < 1e-4 across a varied signal block.
        let mut block = [0.0f32; 64];
        for (i, slot) in block.iter_mut().enumerate() {
            let r = (i / 8) as f32;
            let c = (i % 8) as f32;
            *slot = ((r * 19.0 + c * 31.0).sin() * 120.0) + (r - c) * 4.5;
        }
        let freq = fdct_8x8(&block);
        let recon = idct_8x8(&freq);
        let max_err = block
            .iter()
            .zip(&recon)
            .fold(0.0f32, |m, (&a, &b)| m.max((a - b).abs()));
        assert!(max_err < 1e-4, "DCT/IDCT round-trip max_err={max_err}");

        // 3. Verify full JPEG encode/decode round-trip at high quality.
        let (w, h) = (32u32, 24u32);
        let mut rgba = vec![255u8; (w * h * 4) as usize];
        for y in 0..h {
            for x in 0..w {
                let off = ((y * w + x) * 4) as usize;
                rgba[off] = (x * 8) as u8;
                rgba[off + 1] = (y * 10) as u8;
                rgba[off + 2] = ((x + y) * 4) as u8;
            }
        }
        let encoded = encode_rgba8_to_jpeg(w, h, &rgba, 95).expect("jpeg encode");
        let decoded = decode_jpeg_to_rgba8(&encoded).expect("jpeg decode");
        assert_eq!((decoded.width, decoded.height), (w, h));
        let mut mean_abs_err = 0.0f64;
        for i in (0..rgba.len()).step_by(4) {
            for c in 0..3 {
                mean_abs_err +=
                    f64::from((i32::from(rgba[i + c]) - i32::from(decoded.rgba[i + c])).abs());
            }
        }
        mean_abs_err /= f64::from(w * h * 3);
        assert!(
            mean_abs_err < 3.5,
            "JPEG round-trip mean_abs_err={mean_abs_err}"
        );

        // 4. Verify Ogg CRC32 LUT matches bit-by-bit RFC 3533 calculation.
        let payload = b"OggS-Monorok-Wave3D-CRC32-Parity-Check-0123456789";
        let mut ref_crc = 0u32;
        for &b in payload {
            ref_crc ^= u32::from(b) << 24;
            for _ in 0..8 {
                if (ref_crc & 0x8000_0000) != 0 {
                    ref_crc = (ref_crc << 1) ^ 0x04C1_1DB7;
                } else {
                    ref_crc <<= 1;
                }
            }
        }
        assert_eq!(ogg_crc32(payload), ref_crc);
    }
}
