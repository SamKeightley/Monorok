//! GPU command-buffer builders for laid-out [`UiTree`] widgets (`SPEC.md UI-001`, `TXT-002`).

pub use monorok_2d::{
    encode_msdf_glyphs_bytes, encode_msdf_glyphs_bytes_into, encode_ui_quads_bytes,
    encode_ui_quads_bytes_into, GpuMsdfGlyphCmd, GpuUiPassUniforms, GpuUiQuadCmd,
};

use crate::{AccessRole, MsdfGlyphAtlas, UiNodeId, UiTree};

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
