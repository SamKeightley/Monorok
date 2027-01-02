//! Standard source asset codecs (`AST-001`, `AST-003`):
//! - RIFF/WAVE 16-bit PCM audio decoder & encoder.
//! - glTF 2.0 binary `.glb` zero-copy JSON + BIN chunk splitter.
//! - GPU `BC1` (DXT1) 4x4 RGBA8 block texture compressor.

use crate::AssetError;

/// Decoded mono or stereo PCM audio buffer (`AST-001`).
#[derive(Clone, Debug, PartialEq)]
pub struct DecodedWav {
    pub sample_rate_hz: u32,
    pub channels: u16,
    pub samples: Vec<f32>,
}

/// Encodes normalized `[-1.0, 1.0]` float samples into a standard 44-byte-header RIFF WAVE PCM16 file.
#[must_use]
pub fn encode_wav_pcm16(sample_rate_hz: u32, channels: u16, samples: &[f32]) -> Vec<u8> {
    let ch = channels.max(1);
    let data_bytes = (samples.len() * 2) as u32;
    let riff_size = 36u32.saturating_add(data_bytes);
    let byte_rate = sample_rate_hz * u32::from(ch) * 2;
    let block_align = ch * 2;

    let mut out = Vec::with_capacity(44 + samples.len() * 2);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_size.to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM format tag = 1
    out.extend_from_slice(&ch.to_le_bytes());
    out.extend_from_slice(&sample_rate_hz.to_le_bytes());
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&block_align.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_bytes.to_le_bytes());

    for &s in samples {
        let q = (s.clamp(-1.0, 1.0) * 32_767.0).round() as i16;
        out.extend_from_slice(&q.to_le_bytes());
    }
    out
}

/// Parses a RIFF WAVE 16-bit PCM file into normalized `f32` samples (`AST-001`).
///
/// # Errors
/// Returns [`AssetError`] if the RIFF/WAVE header or chunk bounds are malformed.
pub fn decode_wav_pcm16(bytes: &[u8]) -> Result<DecodedWav, AssetError> {
    decode_wav_any(bytes)
}

/// Parses any standard RIFF WAVE file (`8-bit unsigned`, `16/24/32-bit signed PCM`, `32/64-bit IEEE float`,
/// and `WAVE_FORMAT_EXTENSIBLE`) into normalized `[-1.0, 1.0]` `f32` samples (`AST-001`).
///
/// # Errors
/// Returns [`AssetError`] if the RIFF/WAVE header, format tag, or chunk bounds are malformed.
#[allow(clippy::too_many_lines)]
pub fn decode_wav_any(bytes: &[u8]) -> Result<DecodedWav, AssetError> {
    if bytes.len() < 44 {
        return Err(AssetError::TruncatedHeader {
            actual_bytes: bytes.len(),
        });
    }
    let riff: [u8; 4] = [bytes[0], bytes[1], bytes[2], bytes[3]];
    let wave: [u8; 4] = [bytes[8], bytes[9], bytes[10], bytes[11]];
    if &riff != b"RIFF" || &wave != b"WAVE" {
        return Err(AssetError::InvalidMagic { found: riff });
    }

    let mut cursor = 12usize;
    let mut sample_rate_hz = 48_000u32;
    let mut channels = 1u16;
    let mut fmt_tag = 1u16;
    let mut bits_per_sample = 16u16;

    while cursor + 8 <= bytes.len() {
        let chunk_id = &bytes[cursor..cursor + 4];
        let chunk_len = u32::from_le_bytes([
            bytes[cursor + 4],
            bytes[cursor + 5],
            bytes[cursor + 6],
            bytes[cursor + 7],
        ]) as usize;
        let body_start = cursor + 8;
        let body_end = body_start
            .checked_add(chunk_len)
            .ok_or(AssetError::PayloadOutOfBounds {
                offset: body_start as u64,
                len: chunk_len as u64,
                file_len: bytes.len(),
            })?;
        if body_end > bytes.len() {
            return Err(AssetError::PayloadOutOfBounds {
                offset: body_start as u64,
                len: chunk_len as u64,
                file_len: bytes.len(),
            });
        }
        let body = &bytes[body_start..body_end];
        if chunk_id == b"fmt " && body.len() >= 16 {
            let raw_tag = u16::from_le_bytes([body[0], body[1]]);
            channels = u16::from_le_bytes([body[2], body[3]]).max(1);
            sample_rate_hz = u32::from_le_bytes([body[4], body[5], body[6], body[7]]).max(1_000);
            bits_per_sample = u16::from_le_bytes([body[14], body[15]]);
            fmt_tag = if raw_tag == 0xFFFE && body.len() >= 26 {
                u16::from_le_bytes([body[24], body[25]])
            } else {
                raw_tag
            };
            if fmt_tag != 1 && fmt_tag != 3 {
                return Err(AssetError::UnsupportedVersion {
                    found: u32::from(raw_tag),
                });
            }
        } else if chunk_id == b"data" {
            let samples: Vec<f32> = match (fmt_tag, bits_per_sample) {
                (1, 8) => body
                    .iter()
                    .map(|&u| (f32::from(u) - 128.0) / 128.0)
                    .collect(),
                (1, 16) => body
                    .chunks_exact(2)
                    .map(|p| f32::from(i16::from_le_bytes([p[0], p[1]])) / 32_768.0)
                    .collect(),
                (1, 24) => body
                    .chunks_exact(3)
                    .map(|t| {
                        let sign_ext = if (t[2] & 0x80) != 0 { 0xFF } else { 0x00 };
                        let v = i32::from_le_bytes([t[0], t[1], t[2], sign_ext]);
                        (v as f32) / 8_388_608.0
                    })
                    .collect(),
                (1, 32) => body
                    .chunks_exact(4)
                    .map(|q| {
                        (f64::from(i32::from_le_bytes([q[0], q[1], q[2], q[3]])) / 2_147_483_648.0)
                            as f32
                    })
                    .collect(),
                (3, 32) => body
                    .chunks_exact(4)
                    .map(|q| f32::from_le_bytes([q[0], q[1], q[2], q[3]]).clamp(-1.0, 1.0))
                    .collect(),
                (3, 64) => body
                    .chunks_exact(8)
                    .map(|o| {
                        let mut arr = [0u8; 8];
                        arr.copy_from_slice(o);
                        (f64::from_le_bytes(arr) as f32).clamp(-1.0, 1.0)
                    })
                    .collect(),
                _ => {
                    return Err(AssetError::UnsupportedVersion {
                        found: u32::from(bits_per_sample),
                    });
                }
            };
            return Ok(DecodedWav {
                sample_rate_hz,
                channels,
                samples,
            });
        }
        cursor = body_end + (chunk_len % 2);
    }

    Err(AssetError::TruncatedHeader {
        actual_bytes: bytes.len(),
    })
}

/// Downmixes a mono/multi-channel [`DecodedWav`] to mono and resamples it to `target_sample_rate_hz`
/// using 4-point Catmull-Rom / Hermite cubic interpolation (`AUD-004`).
#[must_use]
pub fn downmix_and_resample_mono(wav: &DecodedWav, target_sample_rate_hz: u32) -> Vec<f32> {
    let ch = usize::from(wav.channels.max(1));
    let mono: Vec<f32> = if ch == 1 {
        wav.samples.clone()
    } else {
        let inv_ch = 1.0 / (ch as f32);
        wav.samples
            .chunks_exact(ch)
            .map(|frame| frame.iter().sum::<f32>() * inv_ch)
            .collect()
    };
    if mono.is_empty() {
        return mono;
    }
    let src_sr = wav.sample_rate_hz.max(1_000);
    let dst_sr = target_sample_rate_hz.max(1_000);
    if src_sr == dst_sr {
        return mono;
    }

    let ratio = f64::from(src_sr) / f64::from(dst_sr);
    let out_len = ((mono.len() as f64) / ratio).round().max(1.0) as usize;
    let len_i = mono.len() as isize;
    let fetch = |idx: isize| mono[idx.clamp(0, len_i - 1) as usize];

    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let pos = (i as f64) * ratio;
        let base = pos.floor() as isize;
        let frac = (pos - (base as f64)) as f32;
        let ym1 = fetch(base - 1);
        let y0 = fetch(base);
        let y1 = fetch(base + 1);
        let y2 = fetch(base + 2);
        let c0 = y0;
        let c1 = 0.5 * (y1 - ym1);
        let c2 = ym1 - 2.5 * y0 + 2.0 * y1 - 0.5 * y2;
        let c3 = 0.5 * (y2 - ym1) + 1.5 * (y0 - y1);
        out.push((((c3 * frac + c2) * frac + c1) * frac + c0).clamp(-1.0, 1.0));
    }
    out
}

/// Zero-copy views of a glTF 2.0 binary `.glb` file's JSON descriptor and binary geometry buffer (`AST-001`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GlbChunks<'a> {
    pub json: &'a [u8],
    pub bin: Option<&'a [u8]>,
}

/// Splits a glTF 2.0 `.glb` container (`magic = b"glTF"`, `version = 2`) without heap allocations (`AST-001`).
///
/// # Errors
/// Returns [`AssetError`] if the 12-byte `.glb` header or chunk bounds are invalid.
pub fn parse_glb_chunks(glb: &[u8]) -> Result<GlbChunks<'_>, AssetError> {
    if glb.len() < 20 {
        return Err(AssetError::TruncatedHeader {
            actual_bytes: glb.len(),
        });
    }
    let magic = [glb[0], glb[1], glb[2], glb[3]];
    if &magic != b"glTF" {
        return Err(AssetError::InvalidMagic { found: magic });
    }
    let version = u32::from_le_bytes([glb[4], glb[5], glb[6], glb[7]]);
    if version != 2 {
        return Err(AssetError::UnsupportedVersion { found: version });
    }

    let mut cursor = 12usize;
    let mut json_slice: Option<&[u8]> = None;
    let mut bin_slice: Option<&[u8]> = None;

    while cursor + 8 <= glb.len() {
        let len = u32::from_le_bytes([
            glb[cursor],
            glb[cursor + 1],
            glb[cursor + 2],
            glb[cursor + 3],
        ]) as usize;
        let kind = u32::from_le_bytes([
            glb[cursor + 4],
            glb[cursor + 5],
            glb[cursor + 6],
            glb[cursor + 7],
        ]);
        let start = cursor + 8;
        let end = start
            .checked_add(len)
            .ok_or(AssetError::PayloadOutOfBounds {
                offset: start as u64,
                len: len as u64,
                file_len: glb.len(),
            })?;
        if end > glb.len() {
            return Err(AssetError::PayloadOutOfBounds {
                offset: start as u64,
                len: len as u64,
                file_len: glb.len(),
            });
        }
        if kind == 0x4E4F_534A {
            json_slice = Some(&glb[start..end]);
        } else if kind == 0x004E_4942 {
            bin_slice = Some(&glb[start..end]);
        }
        cursor = end;
    }

    let json = json_slice.ok_or(AssetError::UnknownAssetKind { raw: 0 })?;
    Ok(GlbChunks {
        json,
        bin: bin_slice,
    })
}

fn pack_rgb565(r: u8, g: u8, b: u8) -> u16 {
    ((u16::from(r) >> 3) << 11) | ((u16::from(g) >> 2) << 5) | (u16::from(b) >> 3)
}

/// Compresses an RGBA8 image into 8-byte GPU `BC1` (DXT1) 4x4 texel blocks (`AST-003`).
///
/// # Errors
/// Returns [`AssetError::PayloadOutOfBounds`] if `rgba.len() < width * height * 4`.
pub fn compress_rgba8_to_bc1(width: u32, height: u32, rgba: &[u8]) -> Result<Vec<u8>, AssetError> {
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
    let mut out = Vec::with_capacity((blocks_x * blocks_y * 8) as usize);

    for by in 0..blocks_y {
        for bx in 0..blocks_x {
            let mut min_rgb = [255u8; 3];
            let mut max_rgb = [0u8; 3];
            let mut texels = [[0u8; 3]; 16];

            for ly in 0..4u32 {
                for lx in 0..4u32 {
                    let px = (bx * 4 + lx).min(width.saturating_sub(1)) as usize;
                    let py = (by * 4 + ly).min(height.saturating_sub(1)) as usize;
                    let off = (py * (width as usize) + px) * 4;
                    let rgb = [rgba[off], rgba[off + 1], rgba[off + 2]];
                    for c in 0..3 {
                        min_rgb[c] = min_rgb[c].min(rgb[c]);
                        max_rgb[c] = max_rgb[c].max(rgb[c]);
                    }
                    texels[(ly * 4 + lx) as usize] = rgb;
                }
            }

            let mut c0 = pack_rgb565(max_rgb[0], max_rgb[1], max_rgb[2]);
            let mut c1 = pack_rgb565(min_rgb[0], min_rgb[1], min_rgb[2]);
            if c0 < c1 {
                std::mem::swap(&mut c0, &mut c1);
                std::mem::swap(&mut max_rgb, &mut min_rgb);
            }

            let mut indices_bits = 0u32;
            // When `c0 == c1`, BC1 hardware enters 3-color + 1-bit transparent-black mode where
            // index `3` decodes to transparent black. Emit all-zero indices so every texel stays
            // opaque `c0`.
            if c0 != c1 {
                for (ti, px_rgb) in texels.iter().enumerate() {
                    let d_max = i32::from(px_rgb[0]).abs_diff(i32::from(max_rgb[0]))
                        + i32::from(px_rgb[1]).abs_diff(i32::from(max_rgb[1]))
                        + i32::from(px_rgb[2]).abs_diff(i32::from(max_rgb[2]));
                    let d_min = i32::from(px_rgb[0]).abs_diff(i32::from(min_rgb[0]))
                        + i32::from(px_rgb[1]).abs_diff(i32::from(min_rgb[1]))
                        + i32::from(px_rgb[2]).abs_diff(i32::from(min_rgb[2]));
                    let total = (d_max + d_min).max(1);
                    let ratio = (d_max * 3 + total / 2) / total;
                    // BC1 2-bit palette codes: 0 -> c0, 2 -> 2/3 c0 + 1/3 c1, 3 -> 1/3 c0 + 2/3 c1, 1 -> c1.
                    let code: u32 = match ratio {
                        0 => 0,
                        1 => 2,
                        2 => 3,
                        _ => 1,
                    };
                    indices_bits |= code << (ti * 2);
                }
            }

            out.extend_from_slice(&c0.to_le_bytes());
            out.extend_from_slice(&c1.to_le_bytes());
            out.extend_from_slice(&indices_bits.to_le_bytes());
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bc1_c0_eq_c1_emits_opaque_zero_indices_never_transparent_black() {
        // Two shades that differ in RGB8 (`100` vs `103`) yet quantize to identical RGB565 endpoints
        // (`c0 == c1`), which previously caused non-zero ratio -> index 3 (transparent black!).
        let mut rgba = [0u8; 4 * 4 * 4];
        for (i, px) in rgba.chunks_exact_mut(4).enumerate() {
            let v = if i % 2 == 0 { 100 } else { 103 };
            px.copy_from_slice(&[v, v, v, 255]);
        }
        let bc1 = compress_rgba8_to_bc1(4, 4, &rgba).unwrap();
        assert_eq!(bc1.len(), 8);
        let c0 = u16::from_le_bytes([bc1[0], bc1[1]]);
        let c1 = u16::from_le_bytes([bc1[2], bc1[3]]);
        let indices = u32::from_le_bytes([bc1[4], bc1[5], bc1[6], bc1[7]]);
        assert_eq!(c0, c1);
        assert_eq!(
            indices, 0,
            "c0 == c1 BC1 block must emit all-zero indices to avoid transparent-black index 3"
        );
    }

    #[test]
    fn bc1_rounds_interpolant_ratio_to_nearest() {
        // Halfway between black (0,0,0) and white (248,252,248): d_max/total ~ 0.5 -> (0.5*3 + 0.5) = 2 (code 3) or 1 (code 2).
        // Specifically test 0.20 (closer to 1/3 -> code 2) vs 0.80 (closer to 1 -> code 1).
        let mut rgba = [0u8; 4 * 4 * 4];
        // Texel 0: max (248, 252, 248)
        rgba[0..4].copy_from_slice(&[248, 252, 248, 255]);
        // Texel 1: min (0, 0, 0)
        rgba[4..8].copy_from_slice(&[0, 0, 0, 255]);
        // Texel 2: ~1/5 of the way from max toward min -> d_max/(d_max+d_min) = 0.2 -> 0.2*3 = 0.6 -> rounds to 1 (code 2)
        rgba[8..12].copy_from_slice(&[198, 202, 198, 255]);
        // Texel 3: ~4/5 of the way from max toward min -> d_max/(d_max+d_min) = 0.8 -> 0.8*3 = 2.4 -> rounds to 2 (code 3)
        rgba[12..16].copy_from_slice(&[50, 50, 50, 255]);
        // Texel 4: ~9/10 of the way from max toward min -> d_max/(d_max+d_min) = 0.9 -> 0.9*3 = 2.7 -> rounds to 3 (code 1)
        rgba[16..20].copy_from_slice(&[25, 25, 25, 255]);
        for i in 5..16 {
            rgba[i * 4..i * 4 + 4].copy_from_slice(&[0, 0, 0, 255]);
        }
        let bc1 = compress_rgba8_to_bc1(4, 4, &rgba).unwrap();
        let indices = u32::from_le_bytes([bc1[4], bc1[5], bc1[6], bc1[7]]);
        assert_eq!(indices & 0b11, 0); // max -> code 0
        assert_eq!((indices >> 2) & 0b11, 1); // min -> code 1
        assert_eq!((indices >> 4) & 0b11, 2); // 0.2 -> rounds to ratio 1 -> code 2
        assert_eq!((indices >> 6) & 0b11, 3); // 0.8 -> rounds to ratio 2 -> code 3
        assert_eq!((indices >> 8) & 0b11, 1); // 0.9 -> rounds to ratio 3 -> code 1
    }
}
