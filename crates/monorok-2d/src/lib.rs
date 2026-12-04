#![forbid(unsafe_code)]
//! `monorok-2d`: Streamlined GPU 2D rendering primitives (`Canvas2D`, `CameraCanvas2D`,
//! `SpriteBatcher`, orthogonal & `2:1` isometric `TilemapLayer`, and 3-channel MSDF vector text)
//! decoupled from retained Flexbox UI layout and localization (`REN-L01`, `TXT-002`).

pub mod canvas2d;
pub mod dynamic_msdf;
pub mod gpu_cmds;
pub mod msdf;
pub mod tilemap;

pub use canvas2d::{CameraCanvas2D, Canvas2D};
pub use dynamic_msdf::{synthesize_unicode_glyph_contours, DynamicMsdfFontAtlas};
pub use gpu_cmds::{
    encode_msdf_glyphs_bytes, encode_msdf_glyphs_bytes_into, encode_ui_quads_bytes,
    encode_ui_quads_bytes_into, GpuMsdfGlyphCmd, GpuUiPassUniforms, GpuUiQuadCmd,
};
pub use msdf::{
    build_default_msdf_atlas, color_contour_edges, sample_msdf_median, MsdfContour, MsdfGlyphAtlas,
    MsdfSegment,
};
pub use tilemap::{TileFlipbook, TilemapLayer, TilemapProjection};

use std::collections::BTreeMap;

use monorok_math::{Vec2, Vec4};

// ============================================================================
// Lite-Tier 2D Instanced Sprite Batcher (`REN-L01`)
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sprite {
    pub position: Vec2,
    pub size: Vec2,
    pub uv_min: Vec2,
    pub uv_max: Vec2,
    pub tint: Vec4,
    pub layer: i16,
    pub z_order: i32,
    pub atlas_texture_id: u32,
    pub rotation_rad: f32,
    pub uv_turn: u8,
    pub additive: bool,
    pub circular_clip: bool,
}

impl Default for Sprite {
    fn default() -> Self {
        Self {
            position: Vec2::ZERO,
            size: Vec2::ONE,
            uv_min: Vec2::ZERO,
            uv_max: Vec2::ONE,
            tint: Vec4::new(1.0, 1.0, 1.0, 1.0),
            layer: 0,
            z_order: 0,
            atlas_texture_id: u32::MAX,
            rotation_rad: 0.0,
            uv_turn: 0,
            additive: false,
            circular_clip: false,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct SpriteDrawBatch {
    pub layer: i16,
    pub atlas_texture_id: u32,
    pub instance_offset: u32,
    pub instance_count: u32,
}

/// Deterministic 2D sprite sorter and instanced batch builder (`REN-L01`).
#[derive(Clone, Debug, Default)]
pub struct SpriteBatcher {
    sprites: Vec<Sprite>,
    batches: Vec<SpriteDrawBatch>,
}

impl SpriteBatcher {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            sprites: Vec::new(),
            batches: Vec::new(),
        }
    }

    pub fn clear(&mut self) {
        self.sprites.clear();
        self.batches.clear();
    }

    pub fn push(&mut self, sprite: Sprite) {
        self.sprites.push(sprite);
    }

    /// Sorts sprites by `(layer, atlas_texture_id, z_order)` and coalesces contiguous runs into
    /// minimal GPU instanced draw calls (`REN-L01`).
    pub fn build_batches(&mut self) -> &[SpriteDrawBatch] {
        self.batches.clear();
        if self.sprites.is_empty() {
            return &self.batches;
        }
        self.sprites
            .sort_by_key(|s| (s.layer, s.atlas_texture_id, s.z_order));

        let mut start = 0usize;
        while start < self.sprites.len() {
            let first = &self.sprites[start];
            let mut end = start + 1;
            while end < self.sprites.len()
                && self.sprites[end].layer == first.layer
                && self.sprites[end].atlas_texture_id == first.atlas_texture_id
            {
                end += 1;
            }
            self.batches.push(SpriteDrawBatch {
                layer: first.layer,
                atlas_texture_id: first.atlas_texture_id,
                instance_offset: start as u32,
                instance_count: (end - start) as u32,
            });
            start = end;
        }
        &self.batches
    }

    #[must_use]
    pub fn sorted_sprites(&self) -> &[Sprite] {
        &self.sprites
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SdfGlyphMetric {
    pub advance_em: f32,
    pub width_em: f32,
    pub height_em: f32,
    pub uv_min: Vec2,
    pub uv_max: Vec2,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PositionedGlyph {
    pub codepoint: char,
    pub rect_min: Vec2,
    pub rect_size: Vec2,
    pub uv_min: Vec2,
    pub uv_max: Vec2,
}

/// Lays out Unicode scalar glyphs from an SDF atlas at arbitrary `font_size_px * ui_scale` (`TXT-002`).
#[must_use]
pub fn layout_sdf_text_line(
    text: &str,
    origin: Vec2,
    font_size_px: f32,
    metrics: &BTreeMap<char, SdfGlyphMetric>,
) -> (Vec<PositionedGlyph>, f32) {
    let mut cursor_x = origin.x;
    let mut out = Vec::with_capacity(text.chars().count());
    let default_metric = SdfGlyphMetric {
        advance_em: 0.55,
        width_em: 0.50,
        height_em: 0.75,
        uv_min: Vec2::ZERO,
        uv_max: Vec2::ONE,
    };

    for ch in text.chars() {
        if ch == ' ' {
            cursor_x += 0.30 * font_size_px;
            continue;
        }
        let m = metrics.get(&ch).copied().unwrap_or(default_metric);
        out.push(PositionedGlyph {
            codepoint: ch,
            rect_min: Vec2::new(cursor_x, origin.y),
            rect_size: Vec2::new(m.width_em * font_size_px, m.height_em * font_size_px),
            uv_min: m.uv_min,
            uv_max: m.uv_max,
        });
        cursor_x += m.advance_em * font_size_px;
    }
    (out, cursor_x - origin.x)
}

#[cfg(test)]
mod tests {
    use super::*;
    use monorok_math::{Camera2D, Color, Rect};

    #[test]
    fn canvas2d_camera_sprites_isometric_tilemap_msdf_and_zero_alloc_encode_work() {
        // 1. `Canvas2D` + closure-scoped `CameraCanvas2D` + zero-alloc GPU byte encoders!
        let atlas = build_default_msdf_atlas(20, 4.0);
        assert!(atlas.width > 0 && atlas.height > 0);
        let mut canvas = Canvas2D::new();
        canvas.rect(Rect::new(10.0, 12.0, 80.0, 40.0), Color::BLUE);
        canvas.circle(Vec2::new(60.0, 60.0), 16.0, Color::GOLD);
        canvas.line(
            Vec2::new(0.0, 0.0),
            Vec2::new(100.0, 50.0),
            2.5,
            Color::WHITE,
        );
        canvas.text("MONOROK 2D", Vec2::new(16.0, 20.0), 18.0, Color::WHITE);

        let cam = Camera2D::new(Vec2::new(50.0, 50.0), Vec2::new(160.0, 90.0), 2.0);
        canvas.with_camera(&cam, |wc| {
            wc.rect(Rect::new(45.0, 45.0, 10.0, 10.0), Color::GREEN);
            wc.circle_stroke(Vec2::new(50.0, 50.0), 12.0, 1.5, Color::RED);
        });

        let mut quads = Vec::new();
        let mut glyphs = Vec::new();
        canvas.drain_into_gpu_batches(320, 180, &atlas, |_| 4.0, &mut quads, &mut glyphs);
        assert!(quads.len() >= 5);
        assert!(glyphs.len() >= 9);

        let mut q_bytes = Vec::new();
        let mut g_bytes = Vec::new();
        encode_ui_quads_bytes_into(&quads, &mut q_bytes);
        encode_msdf_glyphs_bytes_into(&glyphs, &mut g_bytes);
        assert_eq!(q_bytes.len(), quads.len() * 64);
        assert_eq!(g_bytes.len(), glyphs.len() * 48);
        let prev_cap = q_bytes.capacity();
        encode_ui_quads_bytes_into(&quads[..2], &mut q_bytes);
        assert_eq!(q_bytes.capacity(), prev_cap);
        assert_eq!(q_bytes.len(), 2 * 64);

        // 2. `SpriteBatcher` `(layer, atlas, z_order)` draw-call coalescing!
        let mut sb = SpriteBatcher::new();
        for (z, tex) in [(5, 2u32), (1, 1), (3, 1)] {
            sb.push(Sprite {
                position: Vec2::ZERO,
                size: Vec2::splat(16.0),
                uv_min: Vec2::ZERO,
                uv_max: Vec2::ONE,
                tint: Vec4::new(1.0, 1.0, 1.0, 1.0),
                layer: 0,
                z_order: z,
                atlas_texture_id: tex,
                ..Sprite::default()
            });
        }
        let batches = sb.build_batches();
        assert_eq!(batches.len(), 2);
        assert_eq!(batches[0].instance_count, 2);

        let rot_cmd = GpuUiQuadCmd::textured_sprite_ex(
            [12.0, 24.0, 32.0, 32.0],
            [0.0, 0.0, 1.0, 1.0],
            [1.0, 0.8, 0.4, 0.9],
            32_770.0,
            std::f32::consts::FRAC_PI_4,
            3,
            true,
        );
        assert!((rot_cmd.corner_border_pad[0] - std::f32::consts::FRAC_PI_4).abs() < 1e-6);
        assert_eq!(rot_cmd.corner_border_pad[1] as u32, 1 | (3 << 1));
        assert_eq!(rot_cmd.corner_border_pad[2], 1.0);
        assert_eq!(rot_cmd.corner_border_pad[3], 32_770.0);

        // 3. `2:1` `IsometricDiamond` `TilemapLayer` forward & inverse tile picking + destructible tiles!
        let tile_size = Vec2::new(64.0, 32.0);
        let proj = TilemapProjection::IsometricDiamond;
        let mut iso = TilemapLayer::new(8, 8, 0, 1);
        iso.set_tile(3, 4, 7, 10);
        let screen_center = proj.tile_to_world(3.5, 4.5, tile_size);
        assert_eq!(proj.world_to_tile(screen_center, tile_size), (3, 4));
        assert_eq!(iso.apply_explosion_damage(3, 4, 1, 15), 1);
        assert_eq!(iso.tiles[4 * 8 + 3], iso.rubble_tile_id);
    }

    #[test]
    fn mtsdf_atlas_eliminates_bilinear_channel_swap_specks_and_cell_border_bleed() {
        let atlas = build_default_msdf_atlas(48, 6.0);
        let rgba = atlas.to_rgba8_bytes();
        assert_eq!(rgba.len(), (atlas.width * atlas.height * 4) as usize);

        for &ch in atlas.metrics.keys() {
            // 1. Border ring (`uv = 0.0` & `uv = 1.0`) must be strictly 0.0 coverage (zero inter-cell bleed!):
            for t in 0..=32 {
                let f = t as f32 / 32.0;
                for border_uv in [
                    Vec2::new(f, 0.0),
                    Vec2::new(f, 1.0),
                    Vec2::new(0.0, f),
                    Vec2::new(1.0, f),
                ] {
                    let cov = atlas.sample_coverage(ch, border_uv, 4.0);
                    assert!(
                        cov < 0.01,
                        "glyph '{ch}' bled across cell border at uv={border_uv:?}: cov={cov}"
                    );
                }
            }

            // 2. Dense 96x96 sub-texel bilinear sweep: MSDF median must never diverge from true Alpha SDF!
            let m = atlas.metrics[&ch];
            for sy in 0..96 {
                for sx in 0..96 {
                    let guv = Vec2::new((sx as f32 + 0.5) / 96.0, (sy as f32 + 0.5) / 96.0);
                    let [r, g, b] = atlas.sample_glyph_rgb_bilinear(ch, guv);
                    let med = sample_msdf_median(r, g, b);

                    let u = m.uv_min.x + guv.x * (m.uv_max.x - m.uv_min.x);
                    let v = m.uv_min.y + guv.y * (m.uv_max.y - m.uv_min.y);
                    let fx = (u * atlas.width as f32 - 0.5).max(0.0);
                    let fy = (v * atlas.height as f32 - 0.5).max(0.0);
                    let x0 = (fx.floor() as u32).min(atlas.width - 1);
                    let y0 = (fy.floor() as u32).min(atlas.height - 1);
                    let x1 = (x0 + 1).min(atlas.width - 1);
                    let y1 = (y0 + 1).min(atlas.height - 1);
                    let tx = fx - x0 as f32;
                    let ty = fy - y0 as f32;
                    let fa = |x: u32, y: u32| {
                        f32::from(atlas.sdf8[(y * atlas.width + x) as usize]) / 255.0
                    };
                    let true_sdf = (fa(x0, y0) * (1.0 - tx) + fa(x1, y0) * tx) * (1.0 - ty)
                        + (fa(x0, y1) * (1.0 - tx) + fa(x1, y1) * tx) * ty;

                    assert!(
                        (med - true_sdf).abs() < 0.09,
                        "glyph '{ch}' sub-texel MSDF spike at {guv:?}: med={med}, true_sdf={true_sdf}"
                    );
                }
            }
        }
    }
}
