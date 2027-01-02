//! Vulkan 1.3 texture atlas packing (`PbrAtlasPacker`) and 2D/mipmapped/sparse/2D-array/bindless
//! texture upload & in-place tile update helpers (`REN-M03`, `REN-H06`, `AST-003`).

mod bindless;
mod upload;

pub(crate) use bindless::{
    create_sparse_rgba8_2d_array, pack_mipmapped_array_layer_stage, update_rgba8_2d_image_in_place,
    upload_bindless_2d_images_batch, upload_bindless_2d_images_batch_async,
};
pub(crate) use upload::{
    pack_mipmapped_atlas_tile_stage, update_mipmapped_rgba8_atlas_tile,
    upload_mipmapped_rgba8_sampled_atlas, upload_rgba8_sampled_atlas,
    upload_sparse_tiled_rgba8_atlas,
};

/// Synthesizes a `64x64` 4-quadrant procedural `RGBA8` PBR texture atlas:
/// - Tile `0` `(0,0)`: Warm beveled stone albedo
/// - Tile `1` `(1,0)`: Tangent-space normal map `(nx, ny, nz)`
/// - Tile `2` `(0,1)`: Metallic-roughness map `(G = roughness, B = metallic)`
/// - Tile `3` `(1,1)`: Brushed gold trim albedo
#[must_use]
pub fn build_default_pbr_atlas_rgba8() -> (u32, u32, Vec<u8>) {
    let (w, h) = (64u32, 64u32);
    let mut rgba = vec![0u8; (w * h * 4) as usize];
    for y in 0..h {
        for x in 0..w {
            let idx = ((y * w + x) as usize) * 4;
            let tx = x % 32;
            let ty = y % 32;
            let tile = (u32::from(y >= 32) << 1) | u32::from(x >= 32);
            match tile {
                0 => {
                    let mortar = tx <= 1 || ty <= 1 || ty == 16;
                    let c = if mortar {
                        [110, 108, 104]
                    } else {
                        [218, 206, 188]
                    };
                    rgba[idx..idx + 4].copy_from_slice(&[c[0], c[1], c[2], 255]);
                }
                1 => {
                    let nx = if tx == 2 {
                        92
                    } else if tx == 30 {
                        164
                    } else {
                        128
                    };
                    let ny = if ty == 2 {
                        92
                    } else if ty == 30 {
                        164
                    } else {
                        128
                    };
                    rgba[idx..idx + 4].copy_from_slice(&[nx, ny, 245, 255]);
                }
                2 => {
                    let rough = if (tx + ty) % 8 < 4 { 110 } else { 155 };
                    rgba[idx..idx + 4].copy_from_slice(&[255, rough, 128, 255]);
                }
                _ => {
                    let streak = ((tx * 5 + ty) % 16) as u8;
                    rgba[idx..idx + 4].copy_from_slice(&[240 - streak, 198 - streak / 2, 96, 255]);
                }
            }
        }
    }
    (w, h, rgba)
}

/// Dynamic `N×N` `RGBA8` PBR & 2D sprite texture atlas packer scaling automatically to `2x2`, `4x4`,
/// `8x8`, or `16x16` (`256` textures) at configurable `tile_px` resolution (`32x32` default or
/// `256x256` high-res via [`Self::new_high_res_256`]) for `VulkanRenderer`.
#[derive(Clone, Debug)]
pub struct PbrAtlasPacker {
    tile_px: u32,
    tiles: Vec<Vec<u8>>,
}

impl Default for PbrAtlasPacker {
    fn default() -> Self {
        Self::new_with_defaults()
    }
}

impl PbrAtlasPacker {
    pub const TILE_WHITE_ALBEDO: u32 = 4;
    pub const TILE_FLAT_NORMAL: u32 = 5;
    pub const TILE_NEUTRAL_MR: u32 = 6;

    #[must_use]
    pub fn new_with_defaults() -> Self {
        Self::with_tile_size(32)
    }

    /// Creates a crisp `256×256`-per-tile PBR & sprite texture atlas packer (`REN-M03`, `REN-H06`).
    #[must_use]
    pub fn new_high_res_256() -> Self {
        Self::with_tile_size(256)
    }

    /// Creates a dynamic atlas packer where every tile has `tile_px × tile_px` resolution (`16..=1024`).
    #[must_use]
    pub fn with_tile_size(tile_px: u32) -> Self {
        let tp = tile_px.clamp(16, 1024);
        let px_len = (tp as usize) * (tp as usize) * 4;
        let (_, _, base64) = build_default_pbr_atlas_rgba8();
        let mut tiles = Vec::with_capacity(8);

        for quadrant in 0..4usize {
            let ox = (quadrant & 1) * 32;
            let oy = (quadrant >> 1) * 32;
            let mut src32 = [0u8; 32 * 32 * 4];
            for y in 0..32usize {
                for x in 0..32usize {
                    let src = ((oy + y) * 64 + (ox + x)) * 4;
                    let dst = (y * 32 + x) * 4;
                    src32[dst..dst + 4].copy_from_slice(&base64[src..src + 4]);
                }
            }
            tiles.push(resample_rgba8_to_tile(32, 32, &src32, tp));
        }
        tiles.push(vec![255u8; px_len]);
        let mut flat_n = vec![0u8; px_len];
        let mut neut_mr = vec![0u8; px_len];
        for px in 0..((tp as usize) * (tp as usize)) {
            flat_n[px * 4..px * 4 + 4].copy_from_slice(&[128, 128, 255, 255]);
            neut_mr[px * 4..px * 4 + 4].copy_from_slice(&[255, 128, 128, 255]);
        }
        tiles.push(flat_n);
        tiles.push(neut_mr);
        Self { tile_px: tp, tiles }
    }

    #[must_use]
    pub const fn tile_px(&self) -> u32 {
        self.tile_px
    }

    #[must_use]
    pub fn tile_count(&self) -> u32 {
        self.tiles.len() as u32
    }

    #[must_use]
    pub fn tiles(&self) -> &[Vec<u8>] {
        &self.tiles
    }

    /// Bilinearly resamples an arbitrary `src_w × src_h` `RGBA8` image into a `tile_px × tile_px`
    /// atlas tile and returns its `tile_index`.
    pub fn add_rgba8_texture(&mut self, src_w: u32, src_h: u32, rgba8: &[u8]) -> u32 {
        let w = src_w.max(1) as usize;
        let h = src_h.max(1) as usize;
        if rgba8.len() < w * h * 4 {
            return Self::TILE_WHITE_ALBEDO;
        }
        let idx = self.tiles.len() as u32;
        self.tiles
            .push(resample_rgba8_to_tile(src_w, src_h, rgba8, self.tile_px));
        idx
    }

    /// Packs all registered tiles into a square `(grid_dim * tile_px) × (grid_dim * tile_px)` `RGBA8` atlas.
    #[must_use]
    pub fn build_atlas_rgba8(&self) -> (u32, u32, Vec<u8>) {
        let mut grid_dim = 2u32;
        while (grid_dim * grid_dim) < (self.tiles.len() as u32) {
            grid_dim *= 2;
        }
        let tp = self.tile_px as usize;
        let side = (grid_dim as usize) * tp;
        let mut out = vec![0u8; side * side * 4];
        for (i, tile) in self.tiles.iter().enumerate() {
            let tx = (i as u32) % grid_dim;
            let ty = (i as u32) / grid_dim;
            let ox = (tx as usize) * tp;
            let oy = (ty as usize) * tp;
            for y in 0..tp {
                let dst_row = ((oy + y) * side + ox) * 4;
                let src_row = y * tp * 4;
                out[dst_row..dst_row + tp * 4].copy_from_slice(&tile[src_row..src_row + tp * 4]);
            }
        }
        (side as u32, side as u32, out)
    }
}

pub(crate) fn resample_rgba8_to_tile(
    src_w: u32,
    src_h: u32,
    rgba8: &[u8],
    tile_px: u32,
) -> Vec<u8> {
    let w = src_w.max(1) as usize;
    let h = src_h.max(1) as usize;
    let tp = tile_px.max(1) as usize;
    if w == tp && h == tp && rgba8.len() >= tp * tp * 4 {
        return rgba8[..tp * tp * 4].to_vec();
    }
    let mut tile = vec![255u8; tp * tp * 4];
    let inv_tp = 1.0 / (tp as f32);
    for ty in 0..tp {
        let v = ((ty as f32) + 0.5) * inv_tp * (h as f32) - 0.5;
        let y0 = (v.floor().max(0.0) as usize).min(h - 1);
        let y1 = (y0 + 1).min(h - 1);
        let fy = (v - (y0 as f32)).clamp(0.0, 1.0);
        for tx in 0..tp {
            let u = ((tx as f32) + 0.5) * inv_tp * (w as f32) - 0.5;
            let x0 = (u.floor().max(0.0) as usize).min(w - 1);
            let x1 = (x0 + 1).min(w - 1);
            let fx = (u - (x0 as f32)).clamp(0.0, 1.0);
            let dst = (ty * tp + tx) * 4;
            for c in 0..4usize {
                let c00 = f32::from(rgba8[(y0 * w + x0) * 4 + c]);
                let c10 = f32::from(rgba8[(y0 * w + x1) * 4 + c]);
                let c01 = f32::from(rgba8[(y1 * w + x0) * 4 + c]);
                let c11 = f32::from(rgba8[(y1 * w + x1) * 4 + c]);
                let top = c00 + (c10 - c00) * fx;
                let bot = c01 + (c11 - c01) * fx;
                tile[dst + c] = (top + (bot - top) * fy).round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    tile
}

/// Resamples a rectangular `src_w × src_h` `RGBA8` image into `dst_w × dst_h` (preserving `6×1`
/// cubemap strip face boundaries when `dst_w == dst_h * 6` and `src_w == src_h * 6`).
pub(crate) fn resample_rgba8_rect(
    src_w: u32,
    src_h: u32,
    rgba8: &[u8],
    dst_w: u32,
    dst_h: u32,
) -> Vec<u8> {
    let sw = src_w.max(1) as usize;
    let sh = src_h.max(1) as usize;
    let dw = dst_w.max(1) as usize;
    let dh = dst_h.max(1) as usize;
    if sw == dw && sh == dh && rgba8.len() >= dw * dh * 4 {
        return rgba8[..dw * dh * 4].to_vec();
    }
    if rgba8.len() < sw * sh * 4 {
        return vec![255u8; dw * dh * 4];
    }
    let mut out = vec![255u8; dw * dh * 4];
    let is_cube_strip = dw == dh * 6 && sw == sh * 6;
    for dy in 0..dh {
        let v = ((dy as f32) + 0.5) / (dh as f32) * (sh as f32) - 0.5;
        let y0 = (v.floor().max(0.0) as usize).min(sh - 1);
        let y1 = (y0 + 1).min(sh - 1);
        let fy = (v - (y0 as f32)).clamp(0.0, 1.0);
        for dx in 0..dw {
            let (x0, x1, fx) = if is_cube_strip {
                let face = dx / dh;
                let local_dx = dx % dh;
                let u = ((local_dx as f32) + 0.5) / (dh as f32) * (sh as f32) - 0.5;
                let lx0 = (u.floor().max(0.0) as usize).min(sh - 1);
                let lx1 = (lx0 + 1).min(sh - 1);
                (
                    face * sh + lx0,
                    face * sh + lx1,
                    (u - (lx0 as f32)).clamp(0.0, 1.0),
                )
            } else {
                let u = ((dx as f32) + 0.5) / (dw as f32) * (sw as f32) - 0.5;
                let gx0 = (u.floor().max(0.0) as usize).min(sw - 1);
                let gx1 = (gx0 + 1).min(sw - 1);
                (gx0, gx1, (u - (gx0 as f32)).clamp(0.0, 1.0))
            };
            let dst = (dy * dw + dx) * 4;
            for c in 0..4usize {
                let c00 = f32::from(rgba8[(y0 * sw + x0) * 4 + c]);
                let c10 = f32::from(rgba8[(y0 * sw + x1) * 4 + c]);
                let c01 = f32::from(rgba8[(y1 * sw + x0) * 4 + c]);
                let c11 = f32::from(rgba8[(y1 * sw + x1) * 4 + c]);
                let top = c00 + (c10 - c00) * fx;
                let bot = c01 + (c11 - c01) * fx;
                out[dst + c] = (top + (bot - top) * fy).round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    out
}
