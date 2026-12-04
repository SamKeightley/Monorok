//! GPU command-buffer types and zero-unsafe byte encoders for `shaders/ui_msdf_composite.slang` (`SHD-004`).

use std::mem::size_of;

use monorok_math::Vec2;

use crate::MsdfGlyphAtlas;

/// 16-byte `#[repr(C, align(16))]` header matching `GpuUiPassUniforms` in `ui_msdf_composite.slang`.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GpuUiPassUniforms {
    pub width: u32,
    pub height: u32,
    pub quad_count: u32,
    pub glyph_count: u32,
}

const _: () = assert!(size_of::<GpuUiPassUniforms>() == 16);

/// 64-byte `#[repr(C, align(16))]` rounded/bordered/textured 2D quad matching `GpuUiQuadCmd` in Slang.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GpuUiQuadCmd {
    pub rect_px: [f32; 4],
    pub fill_rgba: [f32; 4],
    pub border_rgba: [f32; 4],
    pub corner_border_pad: [f32; 4],
}

const _: () = assert!(size_of::<GpuUiQuadCmd>() == 64);

/// 48-byte `#[repr(C, align(16))]` MSDF glyph draw command matching `GpuMsdfGlyphCmd` in Slang.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GpuMsdfGlyphCmd {
    pub rect_px: [f32; 4],
    pub uv_rect: [f32; 4],
    pub color_rgba: [f32; 4],
}

const _: () = assert!(size_of::<GpuMsdfGlyphCmd>() == 48);

impl GpuUiPassUniforms {
    /// Packs UI/sprite pass dimensions, quad/glyph counts, sprite atlas `tile_px`, and optional
    /// direct-to-swapchain `BGRA8` swizzle flag into the 16-byte uniform header (`SHD-004`).
    #[must_use]
    pub fn with_sprite_flags(
        width: u32,
        height: u32,
        quad_count: u32,
        glyph_count: u32,
        sprite_tile_px: u32,
        bgra_swizzle: bool,
    ) -> Self {
        let tile_div16 = (sprite_tile_px.max(16) / 16).min(127);
        let swiz_bit = if bgra_swizzle { 0x8000_0000 } else { 0 };
        Self {
            width,
            height,
            quad_count: (quad_count & 0x00FF_FFFF) | (tile_div16 << 24) | swiz_bit,
            glyph_count,
        }
    }

    #[must_use]
    pub fn to_le_bytes(self) -> [u8; 16] {
        let mut out = [0u8; 16];
        out[0..4].copy_from_slice(&self.width.to_le_bytes());
        out[4..8].copy_from_slice(&self.height.to_le_bytes());
        out[8..12].copy_from_slice(&self.quad_count.to_le_bytes());
        out[12..16].copy_from_slice(&self.glyph_count.to_le_bytes());
        out
    }
}

impl GpuUiQuadCmd {
    /// Builds an analytical SDF rounded/stroked rectangle (or circle/ring when `w == h == 2*r`).
    #[must_use]
    pub const fn sdf_rounded_rect(
        rect_px: [f32; 4],
        corner_radius_px: f32,
        border_width_px: f32,
        fill_rgba: [f32; 4],
        border_rgba: [f32; 4],
    ) -> Self {
        Self {
            rect_px,
            fill_rgba,
            border_rgba,
            corner_border_pad: [corner_radius_px, border_width_px, 0.0, 0.0],
        }
    }

    /// Builds an analytical GPU capsule-SDF 2D line segment (`corner_border_pad.z = 2.0`).
    #[must_use]
    pub fn sdf_line(start_px: Vec2, end_px: Vec2, thickness_px: f32, color_rgba: [f32; 4]) -> Self {
        let half_t = (thickness_px * 0.5).max(0.5);
        let pad = half_t + 1.5;
        let min_x = start_px.x.min(end_px.x) - pad;
        let min_y = start_px.y.min(end_px.y) - pad;
        let max_x = start_px.x.max(end_px.x) + pad;
        let max_y = start_px.y.max(end_px.y) + pad;
        Self {
            rect_px: [min_x, min_y, max_x - min_x, max_y - min_y],
            fill_rgba: [start_px.x, start_px.y, end_px.x, end_px.y],
            border_rgba: color_rgba,
            corner_border_pad: [half_t, 0.0, 2.0, 0.0],
        }
    }

    /// Builds a textured 2D sprite / tilemap GPU command (`corner_border_pad.z = 1.0`).
    #[must_use]
    pub const fn textured_sprite(
        rect_px: [f32; 4],
        uv_rect: [f32; 4],
        tint_rgba: [f32; 4],
        atlas_tile_index: f32,
    ) -> Self {
        Self::textured_sprite_ex(rect_px, uv_rect, tint_rgba, atlas_tile_index, 0.0, 0, false)
    }

    /// Builds a rotated, quarter-turned, and/or additive textured 2D sprite GPU command
    /// (`corner_border_pad.z = 1.0`, `x = rotation_rad`, `y = additive | (uv_turn << 1)`).
    #[must_use]
    pub const fn textured_sprite_ex(
        rect_px: [f32; 4],
        uv_rect: [f32; 4],
        tint_rgba: [f32; 4],
        atlas_tile_index: f32,
        rotation_rad: f32,
        uv_turn: u8,
        additive: bool,
    ) -> Self {
        Self::textured_sprite_clipped(
            rect_px,
            uv_rect,
            tint_rgba,
            atlas_tile_index,
            rotation_rad,
            uv_turn,
            additive,
            false,
        )
    }

    /// Builds a textured 2D sprite GPU command with optional analytical 1-px anti-aliased
    /// circular/elliptical aperture clipping (`bit 3 = 8u`, e.g. rounded HUD minimap radars).
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub const fn textured_sprite_clipped(
        rect_px: [f32; 4],
        uv_rect: [f32; 4],
        tint_rgba: [f32; 4],
        atlas_tile_index: f32,
        rotation_rad: f32,
        uv_turn: u8,
        additive: bool,
        circular_clip: bool,
    ) -> Self {
        let flags = (if additive { 1u32 } else { 0u32 })
            | (((uv_turn & 3) as u32) << 1)
            | (if circular_clip { 8u32 } else { 0u32 });
        Self {
            rect_px,
            fill_rgba: tint_rgba,
            border_rgba: uv_rect,
            corner_border_pad: [rotation_rad, flags as f32, 1.0, atlas_tile_index],
        }
    }
}

/// Encodes `GpuUiQuadCmd` slices into caller-owned reusable `out` bytes without reallocating (`SHD-004`).
pub fn encode_ui_quads_bytes_into(quads: &[GpuUiQuadCmd], out: &mut Vec<u8>) {
    out.clear();
    let needed = quads.len() * 64;
    if out.capacity() < needed {
        out.reserve(needed - out.capacity());
    }
    for q in quads {
        for arr in [q.rect_px, q.fill_rgba, q.border_rgba, q.corner_border_pad] {
            for f in arr {
                out.extend_from_slice(&f.to_le_bytes());
            }
        }
    }
}

/// Encodes `GpuUiQuadCmd` slices into packed little-endian bytes without `unsafe` (`SHD-004`).
#[must_use]
pub fn encode_ui_quads_bytes(quads: &[GpuUiQuadCmd]) -> Vec<u8> {
    let mut out = Vec::with_capacity(quads.len() * 64);
    encode_ui_quads_bytes_into(quads, &mut out);
    out
}

/// Encodes `GpuMsdfGlyphCmd` slices into caller-owned reusable `out` bytes without reallocating (`SHD-004`).
pub fn encode_msdf_glyphs_bytes_into(glyphs: &[GpuMsdfGlyphCmd], out: &mut Vec<u8>) {
    out.clear();
    let needed = glyphs.len() * 48;
    if out.capacity() < needed {
        out.reserve(needed - out.capacity());
    }
    for g in glyphs {
        for arr in [g.rect_px, g.uv_rect, g.color_rgba] {
            for f in arr {
                out.extend_from_slice(&f.to_le_bytes());
            }
        }
    }
}

/// Encodes `GpuMsdfGlyphCmd` slices into packed little-endian bytes without `unsafe` (`SHD-004`).
#[must_use]
pub fn encode_msdf_glyphs_bytes(glyphs: &[GpuMsdfGlyphCmd]) -> Vec<u8> {
    let mut out = Vec::with_capacity(glyphs.len() * 48);
    encode_msdf_glyphs_bytes_into(glyphs, &mut out);
    out
}

impl MsdfGlyphAtlas {
    /// Expands the 4-channel `MTSDF` (`rgb8` + `sdf8` true Euclidean distance in `Alpha`) into
    /// `RGBA8` bytes for GPU `VkImage` / `ID3D12Resource` upload.
    #[must_use]
    pub fn to_rgba8_bytes(&self) -> Vec<u8> {
        let px_count = (self.width * self.height) as usize;
        let mut rgba = Vec::with_capacity(px_count * 4);
        for (i, chunk) in self.rgb8.chunks_exact(3).enumerate() {
            let a = self.sdf8.get(i).copied().unwrap_or(128);
            rgba.extend_from_slice(&[chunk[0], chunk[1], chunk[2], a]);
        }
        rgba
    }
}
