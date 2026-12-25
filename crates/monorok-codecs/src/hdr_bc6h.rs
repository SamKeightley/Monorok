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

/// Decodes an uncompressed Radiance `.hdr` (`RGBE`) image into `(width, height, linear_rgb)` (`AST-001`).
///
/// # Errors
/// Returns [`AssetError`] if the Radiance header or pixel count is invalid.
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
    // Locate empty line (`\n\n`) separating header from `-Y <H> +X <W>\n` resolution line.
    let mut cursor = 0usize;
    let mut found_sep = false;
    while cursor + 1 < bytes.len() {
        if bytes[cursor] == b'\n' && bytes[cursor + 1] == b'\n' {
            cursor += 2;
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
    let oob = |len: u64| AssetError::PayloadOutOfBounds {
        offset: data_start as u64,
        len,
        file_len: bytes.len(),
    };
    let pixel_count = (width as usize)
        .checked_mul(height as usize)
        .ok_or_else(|| oob(u64::from(width).saturating_mul(u64::from(height))))?;
    let needed = pixel_count
        .checked_mul(4)
        .ok_or_else(|| oob((pixel_count as u64).saturating_mul(4)))?;
    let Some(data_end) = data_start.checked_add(needed) else {
        return Err(oob(needed as u64));
    };
    if data_end > bytes.len() {
        return Err(oob(needed as u64));
    }

    let mut out = Vec::with_capacity(pixel_count);
    for rgbe in bytes[data_start..data_end].chunks_exact(4) {
        if rgbe[3] == 0 {
            out.push(Vec3::ZERO);
        } else {
            let scale = 2.0_f32.powi(i32::from(rgbe[3]) - 128 - 8);
            out.push(Vec3::new(
                (f32::from(rgbe[0]) + 0.5) * scale,
                (f32::from(rgbe[1]) + 0.5) * scale,
                (f32::from(rgbe[2]) + 0.5) * scale,
            ));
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
            let mut bw = BitWriter128::new();
            bw.push(0b00011, 5);
            for &c in &ep0 {
                bw.push(u64::from(c >> 6), 10);
            }
            for &c in &ep1 {
                bw.push(u64::from(c >> 6), 10);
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
}
