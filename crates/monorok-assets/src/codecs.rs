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
            let fmt_tag = u16::from_le_bytes([body[0], body[1]]);
            if fmt_tag != 1 {
                return Err(AssetError::UnsupportedVersion {
                    found: u32::from(fmt_tag),
                });
            }
            channels = u16::from_le_bytes([body[2], body[3]]);
            sample_rate_hz = u32::from_le_bytes([body[4], body[5], body[6], body[7]]);
        } else if chunk_id == b"data" {
            let samples: Vec<f32> = body
                .chunks_exact(2)
                .map(|pair| f32::from(i16::from_le_bytes([pair[0], pair[1]])) / 32_768.0)
                .collect();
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

            let mut lut = [0u32; 4];
            let mut indices_bits = 0u32;
            let _ = &mut lut;
            for (ti, px_rgb) in texels.iter().enumerate() {
                let d_max = i32::from(px_rgb[0]).abs_diff(i32::from(max_rgb[0]))
                    + i32::from(px_rgb[1]).abs_diff(i32::from(max_rgb[1]))
                    + i32::from(px_rgb[2]).abs_diff(i32::from(max_rgb[2]));
                let d_min = i32::from(px_rgb[0]).abs_diff(i32::from(min_rgb[0]))
                    + i32::from(px_rgb[1]).abs_diff(i32::from(min_rgb[1]))
                    + i32::from(px_rgb[2]).abs_diff(i32::from(min_rgb[2]));
                let total = (d_max + d_min).max(1);
                let ratio = (d_max * 3) / total;
                // BC1 2-bit palette codes: 0 -> c0, 2 -> 2/3 c0 + 1/3 c1, 3 -> 1/3 c0 + 2/3 c1, 1 -> c1.
                let code: u32 = match ratio {
                    0 => 0,
                    1 => 2,
                    2 => 3,
                    _ => 1,
                };
                indices_bits |= code << (ti * 2);
            }

            out.extend_from_slice(&c0.to_le_bytes());
            out.extend_from_slice(&c1.to_le_bytes());
            out.extend_from_slice(&indices_bits.to_le_bytes());
        }
    }
    Ok(out)
}
