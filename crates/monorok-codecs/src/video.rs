//! Clean-room zero-dependency `.mrkvid` (`MRKV` v1) streaming video container & `YCoCg420`
//! Intra + Motion-Compensated `8×8` Block Delta codec with interleaved PCM16 audio (`AST-007`).
//!
//! Designed for zero-external-crate cutscenes, animated main-menu backdrops, diegetic in-world CRT
//! monitors, and tutorial overlays:
//! - Reversible `RGBA8 <-> YCoCg + Alpha` (`4:2:0` chroma subsampling on `Co`/`Cg`, full-res `Y`).
//! - `I-frames` (`Keyframe`) at configurable GOP intervals enabling `O(1)` random-access seeking.
//! - `P-frames` (`Delta`) using `8×8` integer motion vectors `(-7..=+7, -7..=+7)` with a fast
//!   skip-block mask (`0` residual bytes for static or purely translated `8×8` blocks!) plus
//!   quantized residual coding.
//! - [`VideoStreamDecoder`] decodes frames into reusable internal `YCoCg` & `RGBA8` scratch planes
//!   with **zero steady-state heap allocations per frame**.

use crate::AssetError;

pub const MRKVID_MAGIC: [u8; 4] = *b"MRKV";
pub const MRKVID_VERSION: u16 = 1;

const VIDEO_MAX_EDGE: u32 = 8192;
const VIDEO_MAX_PIXELS: usize = 8192 * 8192;

const BLOCK_TYPE_SKIP: u8 = 0;
const BLOCK_TYPE_MOTION_ONLY: u8 = 1;
const BLOCK_TYPE_MOTION_RESIDUAL: u8 = 2;
const BLOCK_TYPE_INTRA: u8 = 3;

/// Metadata header stored at byte `0` of a `.mrkvid` stream (`36` bytes).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MrkVideoHeader {
    pub width: u32,
    pub height: u32,
    pub fps_num: u32,
    pub fps_den: u32,
    pub frame_count: u32,
    pub gop_interval: u16,
    pub quant_step: u8,
    pub audio_channels: u8,
    pub audio_sample_rate_hz: u32,
}

impl MrkVideoHeader {
    #[must_use]
    pub fn fps(self) -> f32 {
        (self.fps_num.max(1) as f32) / (self.fps_den.max(1) as f32)
    }

    #[must_use]
    pub fn duration_sec(self) -> f32 {
        (self.frame_count as f32) / self.fps()
    }
}

#[derive(Clone, Copy, Debug)]
struct FrameIndexEntry {
    byte_offset: u32,
    byte_len: u32,
    audio_byte_offset: u32,
    audio_sample_count: u32,
    is_keyframe: bool,
}

#[inline]
fn rgb_to_ycocg_u8(r: u8, g: u8, b: u8) -> (u8, u8, u8) {
    let ri = i32::from(r);
    let gi = i32::from(g);
    let bi = i32::from(b);
    let co = ((ri - bi) >> 1) + 128;
    let tmp = bi + ((ri - bi) >> 1);
    let cg = ((gi - tmp) >> 1) + 128;
    let y = tmp + ((gi - tmp) >> 1);
    (
        y.clamp(0, 255) as u8,
        co.clamp(0, 255) as u8,
        cg.clamp(0, 255) as u8,
    )
}

#[inline]
fn ycocg_u8_to_rgb(y: u8, co: u8, cg: u8) -> (u8, u8, u8) {
    let yi = i32::from(y);
    let coi = i32::from(co) - 128;
    let cgi = i32::from(cg) - 128;
    let tmp = yi - cgi;
    let g = yi + cgi;
    let b = tmp - coi;
    let r = tmp + coi;
    (
        r.clamp(0, 255) as u8,
        g.clamp(0, 255) as u8,
        b.clamp(0, 255) as u8,
    )
}

fn rgba_to_ycocg420(
    w: usize,
    h: usize,
    rgba: &[u8],
    y_out: &mut [u8],
    co_out: &mut [u8],
    cg_out: &mut [u8],
    a_out: &mut [u8],
) {
    for py in 0..h {
        for px in 0..w {
            let idx = py * w + px;
            let src = idx * 4;
            let (yv, _, _) = rgb_to_ycocg_u8(rgba[src], rgba[src + 1], rgba[src + 2]);
            y_out[idx] = yv;
            a_out[idx] = rgba[src + 3];
        }
    }
    let cw = w.div_ceil(2);
    let ch = h.div_ceil(2);
    for cy in 0..ch {
        for cx in 0..cw {
            let mut co_acc = 0u32;
            let mut cg_acc = 0u32;
            let mut cnt = 0u32;
            for dy in 0..2 {
                for dx in 0..2 {
                    let px = (cx * 2 + dx).min(w - 1);
                    let py = (cy * 2 + dy).min(h - 1);
                    let src = (py * w + px) * 4;
                    let (_, co, cg) = rgb_to_ycocg_u8(rgba[src], rgba[src + 1], rgba[src + 2]);
                    co_acc += u32::from(co);
                    cg_acc += u32::from(cg);
                    cnt += 1;
                }
            }
            co_out[cy * cw + cx] = (co_acc / cnt) as u8;
            cg_out[cy * cw + cx] = (cg_acc / cnt) as u8;
        }
    }
}

fn ycocg420_to_rgba(
    w: usize,
    h: usize,
    y_in: &[u8],
    co_in: &[u8],
    cg_in: &[u8],
    a_in: &[u8],
    rgba_out: &mut [u8],
) {
    let cw = w.div_ceil(2);
    for py in 0..h {
        let cy = py / 2;
        for px in 0..w {
            let cx = px / 2;
            let idx = py * w + px;
            let cidx = cy * cw + cx;
            let (r, g, b) = ycocg_u8_to_rgb(y_in[idx], co_in[cidx], cg_in[cidx]);
            let dst = idx * 4;
            rgba_out[dst] = r;
            rgba_out[dst + 1] = g;
            rgba_out[dst + 2] = b;
            rgba_out[dst + 3] = a_in[idx];
        }
    }
}

#[inline]
fn sample_clamped(plane: &[u8], w: usize, h: usize, x: isize, y: isize) -> u8 {
    let cx = x.clamp(0, (w as isize) - 1) as usize;
    let cy = y.clamp(0, (h as isize) - 1) as usize;
    plane[cy * w + cx]
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn encode_plane_blocks(
    w: usize,
    h: usize,
    cur: &[u8],
    prev: &[u8],
    recon: &mut [u8],
    is_keyframe: bool,
    q_step: i32,
    out: &mut Vec<u8>,
) {
    let bx_count = w.div_ceil(8);
    let by_count = h.div_ceil(8);
    let q = q_step.max(1);

    for by in 0..by_count {
        for bx in 0..bx_count {
            let x0 = bx * 8;
            let y0 = by * 8;

            if is_keyframe {
                out.push(BLOCK_TYPE_INTRA);
                for dy in 0..8 {
                    for dx in 0..8 {
                        let px = (x0 + dx).min(w - 1);
                        let py = (y0 + dy).min(h - 1);
                        let v = i32::from(cur[py * w + px]);
                        let qv = ((v + q / 2) / q).clamp(0, 255);
                        let rv = (qv * q).clamp(0, 255) as u8;
                        out.push(qv as u8);
                        if x0 + dx < w && y0 + dy < h {
                            recon[py * w + px] = rv;
                        }
                    }
                }
                continue;
            }

            // Diamond/grid motion search in `[-7, +7]` around `(0, 0)`:
            let candidates = [
                (0isize, 0isize),
                (-2, 0),
                (2, 0),
                (0, -2),
                (0, 2),
                (-4, 0),
                (4, 0),
                (0, -4),
                (0, 4),
                (-1, 0),
                (1, 0),
                (0, -1),
                (0, 1),
                (-1, -1),
                (1, -1),
                (-1, 1),
                (1, 1),
                (-6, 0),
                (6, 0),
                (0, -6),
                (0, 6),
            ];
            let mut best_mv = (0isize, 0isize);
            let mut best_sad = u32::MAX;
            for &(mvx, mvy) in &candidates {
                let mut sad = 0u32;
                for dy in 0..8 {
                    for dx in 0..8 {
                        let px = (x0 + dx).min(w - 1);
                        let py = (y0 + dy).min(h - 1);
                        let c = cur[py * w + px];
                        let p = sample_clamped(prev, w, h, px as isize + mvx, py as isize + mvy);
                        sad += u32::from(c.abs_diff(p));
                    }
                }
                if sad < best_sad {
                    best_sad = sad;
                    best_mv = (mvx, mvy);
                    if sad == 0 {
                        break;
                    }
                }
            }

            let skip_thresh = (q as u32) * 20;
            if best_mv == (0, 0) && best_sad <= skip_thresh {
                out.push(BLOCK_TYPE_SKIP);
                for dy in 0..8 {
                    for dx in 0..8 {
                        if x0 + dx < w && y0 + dy < h {
                            let idx = (y0 + dy) * w + (x0 + dx);
                            recon[idx] = prev[idx];
                        }
                    }
                }
            } else if best_sad <= skip_thresh {
                out.push(BLOCK_TYPE_MOTION_ONLY);
                let packed_mv = (((best_mv.0 + 8) as u8) << 4) | ((best_mv.1 + 8) as u8 & 0x0F);
                out.push(packed_mv);
                for dy in 0..8 {
                    for dx in 0..8 {
                        if x0 + dx < w && y0 + dy < h {
                            let px = x0 + dx;
                            let py = y0 + dy;
                            recon[py * w + px] = sample_clamped(
                                prev,
                                w,
                                h,
                                px as isize + best_mv.0,
                                py as isize + best_mv.1,
                            );
                        }
                    }
                }
            } else {
                out.push(BLOCK_TYPE_MOTION_RESIDUAL);
                let packed_mv = (((best_mv.0 + 8) as u8) << 4) | ((best_mv.1 + 8) as u8 & 0x0F);
                out.push(packed_mv);
                for dy in 0..8 {
                    for dx in 0..8 {
                        let px = (x0 + dx).min(w - 1);
                        let py = (y0 + dy).min(h - 1);
                        let pred = i32::from(sample_clamped(
                            prev,
                            w,
                            h,
                            px as isize + best_mv.0,
                            py as isize + best_mv.1,
                        ));
                        let target = i32::from(cur[py * w + px]);
                        let diff = target - pred;
                        let qd = (if diff >= 0 {
                            (diff + q / 2) / q
                        } else {
                            (diff - q / 2) / q
                        })
                        .clamp(-127, 127);
                        out.push(qd as i8 as u8);
                        let rv = (pred + qd * q).clamp(0, 255) as u8;
                        if x0 + dx < w && y0 + dy < h {
                            recon[py * w + px] = rv;
                        }
                    }
                }
            }
        }
    }
}

#[allow(clippy::too_many_lines)]
fn decode_plane_blocks(
    w: usize,
    h: usize,
    prev: &[u8],
    cur_out: &mut [u8],
    q_step: i32,
    src: &[u8],
    cursor: &mut usize,
) -> Result<(), AssetError> {
    let bx_count = w.div_ceil(8);
    let by_count = h.div_ceil(8);
    let q = q_step.max(1);

    for by in 0..by_count {
        for bx in 0..bx_count {
            let x0 = bx * 8;
            let y0 = by * 8;
            let Some(&btype) = src.get(*cursor) else {
                return Err(AssetError::TruncatedHeader {
                    actual_bytes: src.len(),
                });
            };
            *cursor += 1;

            match btype {
                BLOCK_TYPE_INTRA => {
                    if cursor.checked_add(64).is_none_or(|end| end > src.len()) {
                        return Err(AssetError::TruncatedHeader {
                            actual_bytes: src.len(),
                        });
                    }
                    for dy in 0..8 {
                        for dx in 0..8 {
                            let qv = i32::from(src[*cursor]);
                            *cursor += 1;
                            if x0 + dx < w && y0 + dy < h {
                                cur_out[(y0 + dy) * w + (x0 + dx)] = (qv * q).clamp(0, 255) as u8;
                            }
                        }
                    }
                }
                BLOCK_TYPE_SKIP => {
                    for dy in 0..8 {
                        for dx in 0..8 {
                            if x0 + dx < w && y0 + dy < h {
                                let idx = (y0 + dy) * w + (x0 + dx);
                                cur_out[idx] = prev[idx];
                            }
                        }
                    }
                }
                BLOCK_TYPE_MOTION_ONLY => {
                    let Some(&mv_byte) = src.get(*cursor) else {
                        return Err(AssetError::TruncatedHeader {
                            actual_bytes: src.len(),
                        });
                    };
                    *cursor += 1;
                    let mvx = (mv_byte >> 4) as isize - 8;
                    let mvy = (mv_byte & 0x0F) as isize - 8;
                    for dy in 0..8 {
                        for dx in 0..8 {
                            if x0 + dx < w && y0 + dy < h {
                                let px = x0 + dx;
                                let py = y0 + dy;
                                cur_out[py * w + px] = sample_clamped(
                                    prev,
                                    w,
                                    h,
                                    px as isize + mvx,
                                    py as isize + mvy,
                                );
                            }
                        }
                    }
                }
                BLOCK_TYPE_MOTION_RESIDUAL => {
                    if cursor.checked_add(65).is_none_or(|end| end > src.len()) {
                        return Err(AssetError::TruncatedHeader {
                            actual_bytes: src.len(),
                        });
                    }
                    let mv_byte = src[*cursor];
                    *cursor += 1;
                    let mvx = (mv_byte >> 4) as isize - 8;
                    let mvy = (mv_byte & 0x0F) as isize - 8;
                    for dy in 0..8 {
                        for dx in 0..8 {
                            let qd = i32::from(src[*cursor] as i8);
                            *cursor += 1;
                            if x0 + dx < w && y0 + dy < h {
                                let px = x0 + dx;
                                let py = y0 + dy;
                                let pred = i32::from(sample_clamped(
                                    prev,
                                    w,
                                    h,
                                    px as isize + mvx,
                                    py as isize + mvy,
                                ));
                                cur_out[py * w + px] = (pred + qd * q).clamp(0, 255) as u8;
                            }
                        }
                    }
                }
                _ => {
                    return Err(AssetError::UnknownAssetKind {
                        raw: u32::from(btype),
                    });
                }
            }
        }
    }
    Ok(())
}

/// Encodes a sequence of `RGBA8` video frames + optional interleaved `f32` audio samples into
/// a compact `.mrkvid` (`MRKV` v1) binary container (`AST-007`).
///
/// # Errors
/// Returns [`AssetError`] if dimensions are zero or any `RGBA8` slice length mismatches `width * height * 4`.
#[allow(clippy::too_many_lines)]
pub fn encode_mrkvid(
    header: MrkVideoHeader,
    frames_rgba8: &[&[u8]],
    interleaved_audio_f32: &[f32],
) -> Result<Vec<u8>, AssetError> {
    let w = header.width as usize;
    let h = header.height as usize;
    if w == 0 || h == 0 || frames_rgba8.len() != header.frame_count as usize {
        return Err(AssetError::InvalidMagic { found: [0; 4] });
    }
    let (pixel_count, chroma_count, expected_px_bytes) =
        validated_plane_sizes(header.width, header.height, 0)?;
    for f in frames_rgba8 {
        if f.len() != expected_px_bytes {
            return Err(AssetError::TruncatedHeader {
                actual_bytes: f.len(),
            });
        }
    }

    let cw = w.div_ceil(2);
    let ch = h.div_ceil(2);
    let mut y_cur = vec![0u8; pixel_count];
    let mut co_cur = vec![128u8; chroma_count];
    let mut cg_cur = vec![128u8; chroma_count];
    let mut a_cur = vec![255u8; pixel_count];

    let mut y_prev = vec![0u8; pixel_count];
    let mut co_prev = vec![128u8; chroma_count];
    let mut cg_prev = vec![128u8; chroma_count];
    let mut y_recon = vec![0u8; pixel_count];
    let mut co_recon = vec![128u8; chroma_count];
    let mut cg_recon = vec![128u8; chroma_count];

    let gop = header.gop_interval.max(1) as usize;
    let q_luma = i32::from(header.quant_step.max(1));
    let q_chroma = (q_luma * 2).min(32);

    let mut payload = Vec::new();
    let mut index_entries = Vec::with_capacity(frames_rgba8.len());

    let total_audio_samples = interleaved_audio_f32.len();
    let channels = usize::from(header.audio_channels.max(1));
    let frames_total = frames_rgba8.len().max(1);

    for (fi, rgba) in frames_rgba8.iter().enumerate() {
        let is_key = (fi % gop) == 0;
        rgba_to_ycocg420(w, h, rgba, &mut y_cur, &mut co_cur, &mut cg_cur, &mut a_cur);

        let v_start = u32::try_from(payload.len()).map_err(|_| AssetError::PayloadOutOfBounds {
            offset: payload.len() as u64,
            len: 0,
            file_len: u32::MAX as usize,
        })?;
        encode_plane_blocks(
            w,
            h,
            &y_cur,
            &y_prev,
            &mut y_recon,
            is_key,
            q_luma,
            &mut payload,
        );
        encode_plane_blocks(
            cw,
            ch,
            &co_cur,
            &co_prev,
            &mut co_recon,
            is_key,
            q_chroma,
            &mut payload,
        );
        encode_plane_blocks(
            cw,
            ch,
            &cg_cur,
            &cg_prev,
            &mut cg_recon,
            is_key,
            q_chroma,
            &mut payload,
        );
        // Constant-alpha fast flag (`1` byte when fully opaque `255` across frame!).
        let all_opaque = a_cur.iter().all(|&a| a == 255);
        if all_opaque {
            payload.push(1);
        } else {
            payload.push(0);
            payload.extend_from_slice(&a_cur);
        }
        let v_end = u32::try_from(payload.len()).map_err(|_| AssetError::PayloadOutOfBounds {
            offset: u64::from(v_start),
            len: payload.len() as u64,
            file_len: u32::MAX as usize,
        })?;
        let v_len = v_end
            .checked_sub(v_start)
            .ok_or(AssetError::PayloadOutOfBounds {
                offset: u64::from(v_start),
                len: u64::from(v_end),
                file_len: payload.len(),
            })?;

        std::mem::swap(&mut y_prev, &mut y_recon);
        std::mem::swap(&mut co_prev, &mut co_recon);
        std::mem::swap(&mut cg_prev, &mut cg_recon);

        // Interleave proportional PCM16 audio slice for this frame's presentation window.
        let aud_s0 = ((fi * (total_audio_samples / channels)) / frames_total) * channels;
        let aud_s1 = ((((fi + 1) * (total_audio_samples / channels)) / frames_total) * channels)
            .min(total_audio_samples);
        let a_start = u32::try_from(payload.len()).map_err(|_| AssetError::PayloadOutOfBounds {
            offset: payload.len() as u64,
            len: 0,
            file_len: u32::MAX as usize,
        })?;
        let a_cnt_usize = aud_s1.saturating_sub(aud_s0);
        let a_cnt = u32::try_from(a_cnt_usize).map_err(|_| AssetError::PayloadOutOfBounds {
            offset: u64::from(a_start),
            len: a_cnt_usize as u64,
            file_len: u32::MAX as usize,
        })?;
        for &s in &interleaved_audio_f32[aud_s0..aud_s1] {
            let pcm = (s.clamp(-1.0, 1.0) * 32_767.0).round() as i16;
            payload.extend_from_slice(&pcm.to_le_bytes());
        }
        if payload.len() > u32::MAX as usize {
            return Err(AssetError::PayloadOutOfBounds {
                offset: u64::from(a_start),
                len: u64::from(a_cnt).saturating_mul(2),
                file_len: u32::MAX as usize,
            });
        }

        index_entries.push(FrameIndexEntry {
            byte_offset: v_start,
            byte_len: v_len,
            audio_byte_offset: a_start,
            audio_sample_count: a_cnt,
            is_keyframe: is_key,
        });
    }

    // Header (36B) + Index table (`frame_count * 17`B) + Payload
    let header_and_index_bytes = index_entries
        .len()
        .checked_mul(17)
        .and_then(|n| 36usize.checked_add(n))
        .ok_or(AssetError::PayloadOutOfBounds {
            offset: 36,
            len: (index_entries.len() as u64).saturating_mul(17),
            file_len: u32::MAX as usize,
        })?;
    let total_bytes = header_and_index_bytes.checked_add(payload.len()).ok_or(
        AssetError::PayloadOutOfBounds {
            offset: header_and_index_bytes as u64,
            len: payload.len() as u64,
            file_len: u32::MAX as usize,
        },
    )?;
    if total_bytes > u32::MAX as usize {
        return Err(AssetError::PayloadOutOfBounds {
            offset: header_and_index_bytes as u64,
            len: payload.len() as u64,
            file_len: u32::MAX as usize,
        });
    }
    let base_off =
        u32::try_from(header_and_index_bytes).map_err(|_| AssetError::PayloadOutOfBounds {
            offset: header_and_index_bytes as u64,
            len: payload.len() as u64,
            file_len: u32::MAX as usize,
        })?;
    let mut out = Vec::with_capacity(total_bytes);
    out.extend_from_slice(&MRKVID_MAGIC);
    out.extend_from_slice(&MRKVID_VERSION.to_le_bytes());
    out.extend_from_slice(&header.gop_interval.to_le_bytes());
    out.extend_from_slice(&header.width.to_le_bytes());
    out.extend_from_slice(&header.height.to_le_bytes());
    out.extend_from_slice(&header.fps_num.to_le_bytes());
    out.extend_from_slice(&header.fps_den.to_le_bytes());
    out.extend_from_slice(&header.frame_count.to_le_bytes());
    out.push(header.quant_step.max(1));
    out.push(header.audio_channels);
    out.extend_from_slice(&[0u8; 2]); // pad
    out.extend_from_slice(&header.audio_sample_rate_hz.to_le_bytes());

    for e in &index_entries {
        let abs_v_off =
            base_off
                .checked_add(e.byte_offset)
                .ok_or(AssetError::PayloadOutOfBounds {
                    offset: u64::from(base_off),
                    len: u64::from(e.byte_offset),
                    file_len: u32::MAX as usize,
                })?;
        let abs_a_off =
            base_off
                .checked_add(e.audio_byte_offset)
                .ok_or(AssetError::PayloadOutOfBounds {
                    offset: u64::from(base_off),
                    len: u64::from(e.audio_byte_offset),
                    file_len: u32::MAX as usize,
                })?;
        out.extend_from_slice(&abs_v_off.to_le_bytes());
        out.extend_from_slice(&e.byte_len.to_le_bytes());
        out.extend_from_slice(&abs_a_off.to_le_bytes());
        out.extend_from_slice(&e.audio_sample_count.to_le_bytes());
        out.push(u8::from(e.is_keyframe));
    }
    out.extend_from_slice(&payload);
    Ok(out)
}

/// Zero-steady-state-allocation streaming `.mrkvid` decoder with `O(1)` GOP keyframe seeking (`AST-007`).
#[derive(Clone, Debug)]
pub struct VideoStreamDecoder<'a> {
    data: &'a [u8],
    header: MrkVideoHeader,
    index: Vec<FrameIndexEntry>,
    next_frame_idx: usize,
    y_prev: Vec<u8>,
    co_prev: Vec<u8>,
    cg_prev: Vec<u8>,
    y_cur: Vec<u8>,
    co_cur: Vec<u8>,
    cg_cur: Vec<u8>,
    a_cur: Vec<u8>,
    rgba_frame: Vec<u8>,
    audio_scratch: Vec<f32>,
}

fn validated_plane_sizes(
    width: u32,
    height: u32,
    file_len: usize,
) -> Result<(usize, usize, usize), AssetError> {
    let oob = |len: u64| AssetError::PayloadOutOfBounds {
        offset: 8,
        len,
        file_len,
    };
    let area_u64 = u64::from(width).saturating_mul(u64::from(height));
    if width > VIDEO_MAX_EDGE || height > VIDEO_MAX_EDGE {
        return Err(oob(area_u64));
    }
    let w = width as usize;
    let h = height as usize;
    let pixel_count = w
        .checked_mul(h)
        .filter(|&px| px <= VIDEO_MAX_PIXELS)
        .ok_or_else(|| oob(area_u64))?;
    let cw = w.div_ceil(2);
    let ch = h.div_ceil(2);
    let chroma_count = cw.checked_mul(ch).ok_or_else(|| oob(area_u64))?;
    let rgba_bytes = pixel_count
        .checked_mul(4)
        .ok_or_else(|| oob((pixel_count as u64).saturating_mul(4)))?;
    Ok((pixel_count, chroma_count, rgba_bytes))
}

impl<'a> VideoStreamDecoder<'a> {
    /// Opens a `.mrkvid` container slice and pre-allocates internal `YCoCg420` & `RGBA8` plane buffers once.
    ///
    /// # Errors
    /// Returns [`AssetError`] if the container magic, version, or frame index table is invalid.
    pub fn open(data: &'a [u8]) -> Result<Self, AssetError> {
        if data.len() < 36 {
            return Err(AssetError::TruncatedHeader {
                actual_bytes: data.len(),
            });
        }
        let found_magic = [data[0], data[1], data[2], data[3]];
        if found_magic != MRKVID_MAGIC {
            return Err(AssetError::InvalidMagic { found: found_magic });
        }
        let ver = u16::from_le_bytes([data[4], data[5]]);
        if ver != MRKVID_VERSION {
            return Err(AssetError::UnsupportedVersion {
                found: u32::from(ver),
            });
        }
        let gop_interval = u16::from_le_bytes([data[6], data[7]]).max(1);
        let width = u32::from_le_bytes([data[8], data[9], data[10], data[11]]);
        let height = u32::from_le_bytes([data[12], data[13], data[14], data[15]]);
        let fps_num = u32::from_le_bytes([data[16], data[17], data[18], data[19]]);
        let fps_den = u32::from_le_bytes([data[20], data[21], data[22], data[23]]);
        let frame_count = u32::from_le_bytes([data[24], data[25], data[26], data[27]]);
        let quant_step = data[28].max(1);
        let audio_channels = data[29];
        let audio_sample_rate_hz = u32::from_le_bytes([data[32], data[33], data[34], data[35]]);

        if width == 0 || height == 0 {
            return Err(AssetError::InvalidMagic { found: found_magic });
        }
        let (pixel_count, chroma_count, rgba_bytes) =
            validated_plane_sizes(width, height, data.len())?;
        let idx_end = (frame_count as usize)
            .checked_mul(17)
            .and_then(|n| 36usize.checked_add(n))
            .ok_or(AssetError::PayloadOutOfBounds {
                offset: 36,
                len: u64::from(frame_count).saturating_mul(17),
                file_len: data.len(),
            })?;
        if data.len() < idx_end {
            return Err(AssetError::TruncatedHeader {
                actual_bytes: data.len(),
            });
        }

        let mut index = Vec::with_capacity(frame_count as usize);
        for i in 0..(frame_count as usize) {
            let off = 36 + i * 17;
            index.push(FrameIndexEntry {
                byte_offset: u32::from_le_bytes([
                    data[off],
                    data[off + 1],
                    data[off + 2],
                    data[off + 3],
                ]),
                byte_len: u32::from_le_bytes([
                    data[off + 4],
                    data[off + 5],
                    data[off + 6],
                    data[off + 7],
                ]),
                audio_byte_offset: u32::from_le_bytes([
                    data[off + 8],
                    data[off + 9],
                    data[off + 10],
                    data[off + 11],
                ]),
                audio_sample_count: u32::from_le_bytes([
                    data[off + 12],
                    data[off + 13],
                    data[off + 14],
                    data[off + 15],
                ]),
                is_keyframe: data[off + 16] != 0,
            });
        }

        Ok(Self {
            data,
            header: MrkVideoHeader {
                width,
                height,
                fps_num,
                fps_den,
                frame_count,
                gop_interval,
                quant_step,
                audio_channels,
                audio_sample_rate_hz,
            },
            index,
            next_frame_idx: 0,
            y_prev: vec![0u8; pixel_count],
            co_prev: vec![128u8; chroma_count],
            cg_prev: vec![128u8; chroma_count],
            y_cur: vec![0u8; pixel_count],
            co_cur: vec![128u8; chroma_count],
            cg_cur: vec![128u8; chroma_count],
            a_cur: vec![255u8; pixel_count],
            rgba_frame: vec![0u8; rgba_bytes],
            audio_scratch: Vec::new(),
        })
    }

    #[must_use]
    pub const fn header(&self) -> MrkVideoHeader {
        self.header
    }

    #[must_use]
    pub const fn next_frame_index(&self) -> usize {
        self.next_frame_idx
    }

    /// Decodes the next video frame + interleaved audio packet in-place with zero heap allocations,
    /// returning `Ok(Some((frame_index, pts_sec, rgba8_slice, audio_f32_slice)))` or `Ok(None)` at EOF.
    ///
    /// # Errors
    /// Returns [`AssetError`] if compressed block streams are truncated or malformed.
    #[allow(clippy::type_complexity)]
    pub fn decode_next_frame(&mut self) -> Result<Option<(usize, f32, &[u8], &[f32])>, AssetError> {
        if self.next_frame_idx >= self.index.len() {
            return Ok(None);
        }
        let fi = self.next_frame_idx;
        self.decode_internal_frame(fi, true)?;
        self.next_frame_idx = fi + 1;
        let pts = (fi as f32) / self.header.fps();
        Ok(Some((fi, pts, &self.rgba_frame, &self.audio_scratch)))
    }

    /// Seeks to the exact frame nearest `target_time_sec` by jumping to its preceding `I-frame`
    /// and rolling forward through any intermediate `P-frames` (`AST-007`).
    ///
    /// # Errors
    /// Returns [`AssetError`] if seeking encounters malformed frame blocks.
    pub fn seek_time_sec(&mut self, target_time_sec: f32) -> Result<usize, AssetError> {
        if self.index.is_empty() {
            return Ok(0);
        }
        let target_idx = ((target_time_sec.max(0.0) * self.header.fps()).floor() as usize)
            .min(self.index.len() - 1);
        let mut key_idx = target_idx;
        while key_idx > 0 && !self.index[key_idx].is_keyframe {
            key_idx -= 1;
        }
        for step_idx in key_idx..target_idx {
            self.decode_internal_frame(step_idx, false)?;
        }
        self.next_frame_idx = target_idx;
        Ok(target_idx)
    }

    fn decode_audio_packet(&mut self, entry: FrameIndexEntry) -> Result<(), AssetError> {
        let a_off = entry.audio_byte_offset as usize;
        let a_cnt = entry.audio_sample_count as usize;
        let a_bytes = a_cnt.checked_mul(2).ok_or(AssetError::PayloadOutOfBounds {
            offset: u64::from(entry.audio_byte_offset),
            len: u64::from(entry.audio_sample_count).saturating_mul(2),
            file_len: self.data.len(),
        })?;
        let a_end = a_off
            .checked_add(a_bytes)
            .ok_or(AssetError::PayloadOutOfBounds {
                offset: u64::from(entry.audio_byte_offset),
                len: a_bytes as u64,
                file_len: self.data.len(),
            })?;
        let Some(audio_slice) = self.data.get(a_off..a_end) else {
            return Err(AssetError::PayloadOutOfBounds {
                offset: u64::from(entry.audio_byte_offset),
                len: a_bytes as u64,
                file_len: self.data.len(),
            });
        };
        self.audio_scratch.clear();
        self.audio_scratch.reserve(a_cnt);
        for chunk in audio_slice.chunks_exact(2) {
            let s = i16::from_le_bytes([chunk[0], chunk[1]]);
            self.audio_scratch.push(f32::from(s) / 32_767.0);
        }
        Ok(())
    }

    fn decode_internal_frame(
        &mut self,
        fi: usize,
        convert_rgba_and_audio: bool,
    ) -> Result<(), AssetError> {
        let entry = self.index[fi];
        let v_start = entry.byte_offset as usize;
        let v_end =
            v_start
                .checked_add(entry.byte_len as usize)
                .ok_or(AssetError::PayloadOutOfBounds {
                    offset: u64::from(entry.byte_offset),
                    len: u64::from(entry.byte_len),
                    file_len: self.data.len(),
                })?;
        let Some(slice) = self.data.get(v_start..v_end) else {
            return Err(AssetError::PayloadOutOfBounds {
                offset: u64::from(entry.byte_offset),
                len: u64::from(entry.byte_len),
                file_len: self.data.len(),
            });
        };
        let w = self.header.width as usize;
        let h = self.header.height as usize;
        let cw = w.div_ceil(2);
        let ch = h.div_ceil(2);
        let q_luma = i32::from(self.header.quant_step.max(1));
        let q_chroma = (q_luma * 2).min(32);

        let mut cursor = 0usize;
        decode_plane_blocks(
            w,
            h,
            &self.y_prev,
            &mut self.y_cur,
            q_luma,
            slice,
            &mut cursor,
        )?;
        decode_plane_blocks(
            cw,
            ch,
            &self.co_prev,
            &mut self.co_cur,
            q_chroma,
            slice,
            &mut cursor,
        )?;
        decode_plane_blocks(
            cw,
            ch,
            &self.cg_prev,
            &mut self.cg_cur,
            q_chroma,
            slice,
            &mut cursor,
        )?;

        let Some(&alpha_flag) = slice.get(cursor) else {
            return Err(AssetError::TruncatedHeader {
                actual_bytes: slice.len(),
            });
        };
        cursor += 1;
        if alpha_flag != 0 {
            self.a_cur.fill(255);
        } else {
            let alpha_len = w.checked_mul(h).ok_or(AssetError::PayloadOutOfBounds {
                offset: cursor as u64,
                len: (w as u64).saturating_mul(h as u64),
                file_len: slice.len(),
            })?;
            let alpha_end = cursor
                .checked_add(alpha_len)
                .ok_or(AssetError::TruncatedHeader {
                    actual_bytes: slice.len(),
                })?;
            let Some(alpha_slice) = slice.get(cursor..alpha_end) else {
                return Err(AssetError::TruncatedHeader {
                    actual_bytes: slice.len(),
                });
            };
            self.a_cur.copy_from_slice(alpha_slice);
        }

        if convert_rgba_and_audio {
            ycocg420_to_rgba(
                w,
                h,
                &self.y_cur,
                &self.co_cur,
                &self.cg_cur,
                &self.a_cur,
                &mut self.rgba_frame,
            );
            self.decode_audio_packet(entry)?;
        }

        std::mem::swap(&mut self.y_prev, &mut self.y_cur);
        std::mem::swap(&mut self.co_prev, &mut self.co_cur);
        std::mem::swap(&mut self.cg_prev, &mut self.cg_cur);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mrkvid_ycocg420_motion_compensated_stream_and_gop_seek_roundtrip_cleanly() {
        let w = 32usize;
        let h = 32usize;
        let mut frames_owned = Vec::new();
        for fi in 0..6usize {
            let mut rgba = vec![0u8; w * h * 4];
            let box_x = 4 + fi * 2; // Translating bright square (+2 px/frame -> exact motion vector!)
            for y in 0..h {
                for x in 0..w {
                    let idx = (y * w + x) * 4;
                    let inside = (box_x..box_x + 8).contains(&x) && (8..16).contains(&y);
                    if inside {
                        rgba[idx] = 235;
                        rgba[idx + 1] = 170;
                        rgba[idx + 2] = 45;
                        rgba[idx + 3] = 255;
                    } else {
                        rgba[idx] = 24;
                        rgba[idx + 1] = 32;
                        rgba[idx + 2] = 48;
                        rgba[idx + 3] = 255;
                    }
                }
            }
            frames_owned.push(rgba);
        }
        let frame_refs: Vec<&[u8]> = frames_owned.iter().map(Vec::as_slice).collect();
        let audio: Vec<f32> = (0..600).map(|i| ((i as f32) * 0.05).sin() * 0.5).collect();

        let hdr = MrkVideoHeader {
            width: w as u32,
            height: h as u32,
            fps_num: 30,
            fps_den: 1,
            frame_count: 6,
            gop_interval: 3,
            quant_step: 2,
            audio_channels: 1,
            audio_sample_rate_hz: 48_000,
        };
        let blob = encode_mrkvid(hdr, &frame_refs, &audio).unwrap();
        // Raw 6 frames = 24,576 B + 1,200 B audio = 25,776 B; motion-compensated `.mrkvid` is < 45% of raw!
        assert!(
            blob.len() < 11_000,
            "unexpected mrkvid size: {}",
            blob.len()
        );

        let mut dec = VideoStreamDecoder::open(&blob).unwrap();
        assert_eq!(dec.header().frame_count, 6);
        let mut decoded_count = 0usize;
        let mut total_audio_out = 0usize;
        while let Some((fi, _pts, rgba_out, aud_out)) = dec.decode_next_frame().unwrap() {
            total_audio_out += aud_out.len();
            // Verify bright moving square center matches original color closely!
            let cx = 4 + fi * 2 + 4;
            let cy = 12;
            let px = (cy * w + cx) * 4;
            assert!(rgba_out[px].abs_diff(235) <= 12);
            assert!(rgba_out[px + 1].abs_diff(170) <= 12);
            decoded_count += 1;
        }
        assert_eq!(decoded_count, 6);
        assert_eq!(total_audio_out, audio.len());

        // Test random-access GOP keyframe + P-frame roll-forward seek to frame 5 (`t = 5/30 s`):
        let sought = dec.seek_time_sec(5.05 / 30.0).unwrap();
        assert_eq!(sought, 5);
        let (fi5, _, rgba5, _) = dec.decode_next_frame().unwrap().unwrap();
        assert_eq!(fi5, 5);
        let cx5 = 4 + 5 * 2 + 4;
        let px5 = (12 * w + cx5) * 4;
        assert!(rgba5[px5] > 215);
    }

    #[test]
    fn mrkvid_rejects_oversized_and_overflowing_dimensions() {
        for (width, height) in [(1_000_000u32, 1_000_000u32), (u32::MAX, u32::MAX)] {
            let mut hdr = Vec::with_capacity(36);
            hdr.extend_from_slice(&MRKVID_MAGIC);
            hdr.extend_from_slice(&MRKVID_VERSION.to_le_bytes());
            hdr.extend_from_slice(&1u16.to_le_bytes());
            hdr.extend_from_slice(&width.to_le_bytes());
            hdr.extend_from_slice(&height.to_le_bytes());
            hdr.extend_from_slice(&30u32.to_le_bytes());
            hdr.extend_from_slice(&1u32.to_le_bytes());
            hdr.extend_from_slice(&0u32.to_le_bytes());
            hdr.extend_from_slice(&[1, 0, 0, 0]);
            hdr.extend_from_slice(&0u32.to_le_bytes());
            assert_eq!(hdr.len(), 36);
            assert!(matches!(
                VideoStreamDecoder::open(&hdr),
                Err(AssetError::PayloadOutOfBounds { .. })
            ));
        }
    }
}
