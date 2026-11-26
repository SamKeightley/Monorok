//! GPU command-buffer builders for `shaders/ui_msdf_composite.slang` (`SPEC.md UI-001`, `TXT-002`).

use std::mem::size_of;

use crate::{AccessRole, MsdfGlyphAtlas, UiNodeId, UiTree};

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

/// 64-byte `#[repr(C, align(16))]` rounded/bordered UI quad matching `GpuUiQuadCmd` in Slang.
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
    pub fn sdf_line(
        start_px: monorok_core::Vec2,
        end_px: monorok_core::Vec2,
        thickness_px: f32,
        color_rgba: [f32; 4],
    ) -> Self {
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

    /// Builds a textured 2D sprite / tilemap GPU command (`corner_border_pad.z = 1.0`) sampling
    /// `uv_rect` (`[u_min, v_min, u_max, v_max]`) from `atlas_tile_index` in `gSpriteAtlas`.
    #[must_use]
    pub const fn textured_sprite(
        rect_px: [f32; 4],
        uv_rect: [f32; 4],
        tint_rgba: [f32; 4],
        atlas_tile_index: f32,
    ) -> Self {
        Self {
            rect_px,
            fill_rgba: tint_rgba,
            border_rgba: uv_rect,
            corner_border_pad: [0.0, 0.0, 1.0, atlas_tile_index],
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
    /// Expands the 3-channel `rgb8` MSDF atlas into 4-channel `RGBA8` bytes for GPU `VkImage` upload.
    #[must_use]
    pub fn to_rgba8_bytes(&self) -> Vec<u8> {
        let px_count = (self.width * self.height) as usize;
        let mut rgba = Vec::with_capacity(px_count * 4);
        for chunk in self.rgb8.chunks_exact(3) {
            rgba.extend_from_slice(&[chunk[0], chunk[1], chunk[2], 255]);
        }
        rgba
    }
}

/// Appends GPU quad and MSDF glyph batches for a laid-out [`UiTree`] directly into reusable buffers
/// without cloning `AccessSemanticNode` strings or allocating temporary `Vec`s.
pub fn append_ui_gpu_batches_into(
    ui: &UiTree,
    atlas: &MsdfGlyphAtlas,
    hovered_node: Option<UiNodeId>,
    quads: &mut Vec<GpuUiQuadCmd>,
    glyphs: &mut Vec<GpuMsdfGlyphCmd>,
) {
    for (id, role, label, bounds, _focusable) in ui.iter_semantic_nodes() {
        if id.0 == 0
            || label.starts_with("Viewport3D")
            || label.starts_with("StudioMainWorkspace")
            || bounds.width < 1.0
            || bounds.height < 1.0
        {
            continue;
        }
        let is_hovered = hovered_node == Some(id);
        let fill_rgba = match (role, is_hovered) {
            (AccessRole::Button, true) => [0.22, 0.36, 0.56, 0.94],
            (AccessRole::Button, false) => [0.13, 0.20, 0.31, 0.88],
            (AccessRole::Slider, true) => [0.14, 0.22, 0.34, 0.92],
            (AccessRole::Slider, false) => [0.09, 0.13, 0.20, 0.88],
            (AccessRole::Heading, _) => [0.12, 0.19, 0.30, 0.94],
            _ => [0.05, 0.07, 0.11, 0.84],
        };
        let border_rgba = if is_hovered {
            [0.95, 0.45, 0.16, 1.0]
        } else if role == AccessRole::Heading {
            [0.38, 0.64, 0.92, 0.98]
        } else {
            [0.24, 0.42, 0.64, 0.92]
        };
        quads.push(GpuUiQuadCmd {
            rect_px: [bounds.x, bounds.y, bounds.width, bounds.height],
            fill_rgba,
            border_rgba,
            corner_border_pad: [4.0, 1.25, 0.0, 0.0],
        });

        if label.is_empty() {
            continue;
        }

        let glyph_h = (bounds.height - 8.0).clamp(10.0, 18.0);
        let mut cursor_x = bounds.x + 8.0;
        let glyph_y = bounds.y + (bounds.height - glyph_h) * 0.5;
        let max_x = bounds.x + bounds.width - 6.0;

        for ch in label.chars() {
            if cursor_x + glyph_h * 0.6 > max_x {
                break;
            }
            if ch == ' ' {
                cursor_x += glyph_h * 0.35;
                continue;
            }
            let upper = ch.to_ascii_uppercase();
            if let Some(metric) = atlas.metrics.get(&upper).or_else(|| atlas.metrics.get(&ch)) {
                let gw = glyph_h * metric.width_em;
                glyphs.push(GpuMsdfGlyphCmd {
                    rect_px: [cursor_x, glyph_y, gw, glyph_h],
                    uv_rect: [
                        metric.uv_min.x,
                        metric.uv_min.y,
                        metric.uv_max.x,
                        metric.uv_max.y,
                    ],
                    color_rgba: [0.95, 0.96, 0.98, 1.0],
                });
                cursor_x += glyph_h * metric.advance_em;
            } else {
                cursor_x += glyph_h * 0.48;
            }
        }
    }
}

/// Compiles a laid-out [`UiTree`] and [`MsdfGlyphAtlas`] into GPU quad and MSDF glyph batches.
#[must_use]
pub fn build_ui_gpu_batches(
    ui: &UiTree,
    atlas: &MsdfGlyphAtlas,
    hovered_node: Option<UiNodeId>,
) -> (Vec<GpuUiQuadCmd>, Vec<GpuMsdfGlyphCmd>) {
    let mut quads = Vec::new();
    let mut glyphs = Vec::new();
    append_ui_gpu_batches_into(ui, atlas, hovered_node, &mut quads, &mut glyphs);
    (quads, glyphs)
}
