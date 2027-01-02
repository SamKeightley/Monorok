//! Radiance `.hdr` (`RGBE`) image importer/exporter (`AST-001`) and `BC6H` (`UF16`) unsigned
//! half-float HDR block texture compressor (`AST-003`).

use std::fmt::Write as _;

use monorok_core::Vec3;

use crate::AssetError;

const HDR_MAX_EDGE: u32 = 8192;

/// Converts non-negative `f32` to IEEE-754 binary16 (`f16` bits) clamped to finite positive range.
#[must_use]
pub fn f32_to_uf16_bits(val: f32) -> u16 {
    let v = val.clamp(0.0, 65_504.0);
    let bits = v.to_bits();
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;
    if exp <= 127 - 15 {
        if exp < 127 - 24 {
            0
        } else {
            let shift = 127 - 14 - exp;
            (((mant | 0x0080_0000) >> (13 + shift)) as u16) & 0x03FF
        }
    } else if exp >= 127 + 16 {
        0x7BFF
    } else {
        let h_exp = ((exp - 127 + 15) as u16) << 10;
        let h_mant = (mant >> 13) as u16;
        h_exp | h_mant
    }
}

/// Converts unsigned IEEE-754 binary16 (`f16` bits) back to `f32`.
#[must_use]
pub fn uf16_bits_to_f32(half: u16) -> f32 {
    let exp = u32::from((half >> 10) & 0x1F);
    let mant = u32::from(half & 0x03FF);
    if exp == 0 {
        if mant == 0 {
            0.0
        } else {
            (mant as f32) * 2.0_f32.powi(-24)
        }
    } else {
        let f_bits = ((exp + 127 - 15) << 23) | (mant << 13);
        f32::from_bits(f_bits)
    }
}

/// Encodes linear HDR `Vec3` pixels into an uncompressed Radiance `.hdr` (`RGBE`) file (`AST-001`).
#[must_use]
pub fn encode_radiance_hdr(width: u32, height: u32, pixels: &[Vec3]) -> Vec<u8> {
    let mut out = String::new();
    out.push_str("#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n");
    let _ = writeln!(out, "-Y {height} +X {width}");
    let mut bytes = out.into_bytes();
    bytes.reserve((width * height * 4) as usize);

    for &px in pixels.iter().take((width * height) as usize) {
        let r = px.x.max(0.0);
        let g = px.y.max(0.0);
        let b = px.z.max(0.0);
        let max_c = r.max(g).max(b);
        if max_c < 1e-32 {
            bytes.extend_from_slice(&[0, 0, 0, 0]);
        } else {
            let exp = max_c.log2().ceil() as i32;
            let scale = 256.0 / 2.0_f32.powi(exp);
            let e_byte = (exp + 128).clamp(1, 255) as u8;
            bytes.extend_from_slice(&[
                (r * scale).clamp(0.0, 255.0) as u8,
                (g * scale).clamp(0.0, 255.0) as u8,
                (b * scale).clamp(0.0, 255.0) as u8,
                e_byte,
            ]);
        }
    }
    bytes
}

fn rgbe_to_vec3(r: u8, g: u8, b: u8, e: u8) -> Vec3 {
    if e == 0 {
        Vec3::ZERO
    } else {
        let scale = 2.0_f32.powi(i32::from(e) - 128 - 8);
        Vec3::new(
            (f32::from(r) + 0.5) * scale,
            (f32::from(g) + 0.5) * scale,
            (f32::from(b) + 0.5) * scale,
        )
    }
}

/// Decodes a Radiance `.hdr` (`RGBE`) image (uncompressed or standard adaptive RLE scanlines)
/// into `(width, height, linear_rgb)` (`AST-001`).
///
/// # Errors
/// Returns [`AssetError`] if the Radiance header, RLE stream, or pixel count is invalid.
#[allow(clippy::too_many_lines)]
pub fn decode_radiance_hdr(bytes: &[u8]) -> Result<(u32, u32, Vec<Vec3>), AssetError> {
    if !bytes.starts_with(b"#?RADIANCE") && !bytes.starts_with(b"#?RGBE") {
        return Err(AssetError::InvalidMagic {
            found: [
                bytes.first().copied().unwrap_or(0),
                bytes.get(1).copied().unwrap_or(0),
                bytes.get(2).copied().unwrap_or(0),
                bytes.get(3).copied().unwrap_or(0),
            ],
        });
    }
    // Locate empty line (`\n\n` or `\r\n\r\n`) separating header from `-Y <H> +X <W>\n` resolution line.
    let mut cursor = 0usize;
    let mut found_sep = false;
    while cursor + 1 < bytes.len() {
        if bytes[cursor] == b'\n' && bytes[cursor + 1] == b'\n' {
            cursor += 2;
            found_sep = true;
            break;
        }
        if cursor + 3 < bytes.len()
            && bytes[cursor] == b'\r'
            && bytes[cursor + 1] == b'\n'
            && bytes[cursor + 2] == b'\r'
            && bytes[cursor + 3] == b'\n'
        {
            cursor += 4;
            found_sep = true;
            break;
        }
        cursor += 1;
    }
    if !found_sep {
        return Err(AssetError::TruncatedHeader {
            actual_bytes: bytes.len(),
        });
    }
    let Some(res_end_rel) = bytes[cursor..].iter().position(|&b| b == b'\n') else {
        return Err(AssetError::TruncatedHeader {
            actual_bytes: bytes.len(),
        });
    };
    let res_line = String::from_utf8_lossy(&bytes[cursor..cursor + res_end_rel]);
    let parts: Vec<&str> = res_line.split_whitespace().collect();
    if parts.len() != 4 || parts[0] != "-Y" || parts[2] != "+X" {
        return Err(AssetError::TruncatedHeader {
            actual_bytes: bytes.len(),
        });
    }
    let Ok(height) = parts[1].parse::<u32>() else {
        return Err(AssetError::TruncatedHeader {
            actual_bytes: bytes.len(),
        });
    };
    let Ok(width) = parts[3].parse::<u32>() else {
        return Err(AssetError::TruncatedHeader {
            actual_bytes: bytes.len(),
        });
    };
    if width == 0 || height == 0 || width > HDR_MAX_EDGE || height > HDR_MAX_EDGE {
        return Err(AssetError::PayloadOutOfBounds {
            offset: cursor as u64,
            len: u64::from(width).saturating_mul(u64::from(height)),
            file_len: bytes.len(),
        });
    }
    let data_start = cursor + res_end_rel + 1;
    let oob = |offset: usize, len: u64| AssetError::PayloadOutOfBounds {
        offset: offset as u64,
        len,
        file_len: bytes.len(),
    };
    let w = width as usize;
    let h = height as usize;
    let pixel_count = w.checked_mul(h).ok_or_else(|| {
        oob(
            data_start,
            u64::from(width).saturating_mul(u64::from(height)),
        )
    })?;

    let mut out = Vec::with_capacity(pixel_count);
    let mut scanline = vec![0u8; w * 4];
    let mut pos = data_start;

    for _y in 0..h {
        let Some(hdr_end) = pos.checked_add(4) else {
            return Err(oob(pos, 4));
        };
        if hdr_end > bytes.len() {
            return Err(oob(pos, 4));
        }
        let b0 = bytes[pos];
        let b1 = bytes[pos + 1];
        let b2 = bytes[pos + 2];
        let b3 = bytes[pos + 3];

        // Standard Radiance adaptive RLE scanline (`2, 2, hi_width, lo_width`) for widths in 8..=32767.
        let is_new_rle = (8..=0x7FFF).contains(&w)
            && b0 == 2
            && b1 == 2
            && (b2 & 0x80) == 0
            && (((usize::from(b2) << 8) | usize::from(b3)) == w);

        if is_new_rle {
            pos = hdr_end;
            for ch in 0..4usize {
                let mut x = 0usize;
                while x < w {
                    let Some(&code) = bytes.get(pos) else {
                        return Err(oob(pos, 1));
                    };
                    pos += 1;
                    if code > 128 {
                        let count = usize::from(code - 128);
                        if count == 0 || x + count > w {
                            return Err(oob(pos, count as u64));
                        }
                        let Some(&val) = bytes.get(pos) else {
                            return Err(oob(pos, 1));
                        };
                        pos += 1;
                        for i in 0..count {
                            scanline[(x + i) * 4 + ch] = val;
                        }
                        x += count;
                    } else {
                        let count = usize::from(code);
                        if count == 0 || x + count > w {
                            return Err(oob(pos, count as u64));
                        }
                        let Some(run_end) = pos.checked_add(count) else {
                            return Err(oob(pos, count as u64));
                        };
                        if run_end > bytes.len() {
                            return Err(oob(pos, count as u64));
                        }
                        for i in 0..count {
                            scanline[(x + i) * 4 + ch] = bytes[pos + i];
                        }
                        pos = run_end;
                        x += count;
                    }
                }
            }
            for rgbe in scanline.chunks_exact(4) {
                out.push(rgbe_to_vec3(rgbe[0], rgbe[1], rgbe[2], rgbe[3]));
            }
        } else {
            let Some(row_bytes) = w.checked_mul(4) else {
                return Err(oob(pos, (w as u64).saturating_mul(4)));
            };
            let Some(row_end) = pos.checked_add(row_bytes) else {
                return Err(oob(pos, row_bytes as u64));
            };
            if row_end > bytes.len() {
                return Err(oob(pos, row_bytes as u64));
            }
            for rgbe in bytes[pos..row_end].chunks_exact(4) {
                out.push(rgbe_to_vec3(rgbe[0], rgbe[1], rgbe[2], rgbe[3]));
            }
            pos = row_end;
        }
    }
    Ok((width, height, out))
}

struct BitWriter128 {
    lo: u64,
    hi: u64,
    pos: u32,
}

impl BitWriter128 {
    const fn new() -> Self {
        Self {
            lo: 0,
            hi: 0,
            pos: 0,
        }
    }

    fn push(&mut self, val: u64, bits: u32) {
        for i in 0..bits {
            let bit = (val >> i) & 1;
            if self.pos < 64 {
                self.lo |= bit << self.pos;
            } else if self.pos < 128 {
                self.hi |= bit << (self.pos - 64);
            }
            self.pos += 1;
        }
    }

    fn finish(self) -> [u8; 16] {
        let mut out = [0u8; 16];
        out[0..8].copy_from_slice(&self.lo.to_le_bytes());
        out[8..16].copy_from_slice(&self.hi.to_le_bytes());
        out
    }
}

/// Compresses linear HDR `Vec3` pixels into 16-byte `BC6H` (`UF16` Mode 3 `0x03`, 1-subset 10-bit
/// endpoints + 4-bit weights) GPU blocks (`AST-003`).
#[must_use]
pub fn compress_hdr_to_bc6h_uf16(width: u32, height: u32, pixels: &[Vec3]) -> Vec<u8> {
    let blocks_x = width.max(1).div_ceil(4);
    let blocks_y = height.max(1).div_ceil(4);
    let mut out = Vec::with_capacity((blocks_x * blocks_y * 16) as usize);

    for by in 0..blocks_y {
        for bx in 0..blocks_x {
            let mut block = [Vec3::ZERO; 16];
            let mut min_h = [u16::MAX; 3];
            let mut max_h = [0u16; 3];
            let mut half_px = [[0u16; 3]; 16];

            for ly in 0..4u32 {
                for lx in 0..4u32 {
                    let px_x = (bx * 4 + lx).min(width.saturating_sub(1));
                    let px_y = (by * 4 + ly).min(height.saturating_sub(1));
                    let c = pixels
                        .get((px_y * width + px_x) as usize)
                        .copied()
                        .unwrap_or(Vec3::ZERO);
                    let idx = (ly * 4 + lx) as usize;
                    block[idx] = c;
                    let hr = f32_to_uf16_bits(c.x);
                    let hg = f32_to_uf16_bits(c.y);
                    let hb = f32_to_uf16_bits(c.z);
                    half_px[idx] = [hr, hg, hb];
                    min_h[0] = min_h[0].min(hr);
                    min_h[1] = min_h[1].min(hg);
                    min_h[2] = min_h[2].min(hb);
                    max_h[0] = max_h[0].max(hr);
                    max_h[1] = max_h[1].max(hg);
                    max_h[2] = max_h[2].max(hb);
                }
            }

            // Ensure anchor texel 0 has MSB=0 in its 4-bit weight (`index <= 7`) by swapping endpoints if needed.
            let span_sum = u32::from(max_h[0].saturating_sub(min_h[0]))
                + u32::from(max_h[1].saturating_sub(min_h[1]))
                + u32::from(max_h[2].saturating_sub(min_h[2]));
            let mut indices = [0u8; 16];
            for (i, hp) in half_px.iter().enumerate() {
                let num = u32::from(hp[0].saturating_sub(min_h[0]))
                    + u32::from(hp[1].saturating_sub(min_h[1]))
                    + u32::from(hp[2].saturating_sub(min_h[2]));
                indices[i] = (num * 15 + span_sum / 2)
                    .checked_div(span_sum)
                    .map_or(0, |q| q.min(15) as u8);
            }
            let (ep0, ep1) = if indices[0] >= 8 {
                for idx in &mut indices {
                    *idx = 15 - *idx;
                }
                (max_h, min_h)
            } else {
                (min_h, max_h)
            };

            // BC6H Mode 3 (`mode bits = 0b00011`, 5 bits): 10-bit RGB0 + 10-bit RGB1 (60 bits) + 63 index bits = 128 bits!
            // Hardware `UF16` finish-unquantize scales 16-bit unquantized values by `31 / 64`
            // (`(val * 31) >> 6`), so apply the inverse `64 / 31` pre-scale before 10-bit
            // quantization (`>> 6`) to preserve original HDR radiance on GPU decode.
            let quantize_uf16_10bit = |half_bits: u16| -> u64 {
                let pre_scaled = ((u32::from(half_bits) * 64) / 31).min(0xFFFF);
                u64::from(pre_scaled >> 6)
            };
            let mut bw = BitWriter128::new();
            bw.push(0b00011, 5);
            for &c in &ep0 {
                bw.push(quantize_uf16_10bit(c), 10);
            }
            for &c in &ep1 {
                bw.push(quantize_uf16_10bit(c), 10);
            }
            bw.push(u64::from(indices[0] & 0x07), 3);
            for &idx in indices.iter().skip(1) {
                bw.push(u64::from(idx & 0x0F), 4);
            }
            debug_assert_eq!(bw.pos, 128);
            out.extend_from_slice(&bw.finish());
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bc6h_unquantize_uf16_10bit(q: u16) -> u16 {
        let u: u32 = if q == 0 {
            0
        } else if q >= 0x3FF {
            0xFFFF
        } else {
            (u32::from(q) << 6) + 32
        };
        ((u * 31) >> 6) as u16
    }

    #[test]
    fn hdr_rejects_overflowing_and_unparseable_dimensions() {
        assert!(matches!(
            decode_radiance_hdr(b"#?RADIANCE\n\n-Y 65536 +X 65536\n"),
            Err(AssetError::PayloadOutOfBounds { .. })
        ));
        assert!(matches!(
            decode_radiance_hdr(b"#?RADIANCE\n\n-Y foo +X bar\n"),
            Err(AssetError::TruncatedHeader { .. })
        ));
        assert!(matches!(
            decode_radiance_hdr(b"#?RADIANCE\n\n-Y 0 +X 0\n"),
            Err(AssetError::PayloadOutOfBounds { .. })
        ));
    }

    #[test]
    fn bc6h_uf16_endpoint_quantization_matches_gpu_31_over_64_unquantize() {
        let src = Vec3::new(1.0, 4.0, 64.0);
        let pixels = vec![src; 16];
        let block = compress_hdr_to_bc6h_uf16(4, 4, &pixels);
        assert_eq!(block.len(), 16);
        let lo = u64::from_le_bytes(block[0..8].try_into().unwrap());
        assert_eq!(lo & 0x1F, 0b00011);
        let r0_q = ((lo >> 5) & 0x3FF) as u16;
        let g0_q = ((lo >> 15) & 0x3FF) as u16;
        let b0_q = ((lo >> 25) & 0x3FF) as u16;

        let r_dec = uf16_bits_to_f32(bc6h_unquantize_uf16_10bit(r0_q));
        let g_dec = uf16_bits_to_f32(bc6h_unquantize_uf16_10bit(g0_q));
        let b_dec = uf16_bits_to_f32(bc6h_unquantize_uf16_10bit(b0_q));
        assert!((r_dec - 1.0).abs() < 0.05, "r_dec={r_dec}");
        assert!((g_dec - 4.0).abs() < 0.2, "g_dec={g_dec}");
        assert!((b_dec - 64.0).abs() < 3.0, "b_dec={b_dec}");
    }

    #[test]
    fn hdr_decodes_standard_adaptive_rle_scanlines() {
        let width = 16u32;
        let height = 2u32;
        let mut hdr = b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 2 +X 16\n".to_vec();
        // Scanline 0: RLE header (2, 2, 0, 16) + 4 channels with RLE runs (128+16 = 144)
        // RGBE = (128, 64, 32, 129) -> scale = 2^(129-128-8) = 2^-7 = 1/128
        hdr.extend_from_slice(&[2, 2, 0, 16]);
        hdr.extend_from_slice(&[128 + 16, 128]); // R channel: 16 copies of 128
        hdr.extend_from_slice(&[128 + 16, 64]); // G channel: 16 copies of 64
        hdr.extend_from_slice(&[128 + 16, 32]); // B channel: 16 copies of 32
        hdr.extend_from_slice(&[128 + 16, 129]); // E channel: 16 copies of 129

        // Scanline 1: mix of literal (4 bytes) + RLE run (12 bytes) per channel
        hdr.extend_from_slice(&[2, 2, 0, 16]);
        for val in [200u8, 100, 50, 130] {
            hdr.push(4); // 4 literal bytes
            hdr.extend_from_slice(&[val, val, val, val]);
            hdr.extend_from_slice(&[128 + 12, val]); // 12 repeated bytes
        }

        let (dw, dh, pixels) = decode_radiance_hdr(&hdr).unwrap();
        assert_eq!((dw, dh), (width, height));
        assert_eq!(pixels.len(), 32);
        let expected_row0 = rgbe_to_vec3(128, 64, 32, 129);
        let expected_row1 = rgbe_to_vec3(200, 100, 50, 130);
        for px in &pixels[0..16] {
            assert!((*px - expected_row0).length() < 1e-5);
        }
        for px in &pixels[16..32] {
            assert!((*px - expected_row1).length() < 1e-5);
        }
    }
}
