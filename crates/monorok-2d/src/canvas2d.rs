//! Idiomatic, zero-steady-state-allocation GPU 2D shape, spline, sprite, and MSDF text canvas (`REN-L01`, `UI-001`).
//!
//! Emits analytical signed-distance shapes (`Rect`, rounded rects, circles, rings, thick capsule
//! lines, Bezier & Catmull-Rom splines), textured sprites, and 3-channel MSDF vector text directly
//! into `shaders/ui_msdf_composite.slang`, with closure-scoped [`Camera2D`] world views (`with_camera`).

use std::f32::consts::TAU;

use monorok_math::{Camera2D, Color, Rect, Vec2};

use crate::{
    GpuMsdfGlyphCmd, GpuUiQuadCmd, MsdfGlyphAtlas, SpriteBatcher, TilemapLayer, TilemapProjection,
};

#[derive(Clone, Debug)]
enum CanvasDrawItem {
    Quad(GpuUiQuadCmd),
    Sprite {
        rect_px: [f32; 4],
        uv_rect: [f32; 4],
        tint_rgba: [f32; 4],
        texture_id: u32,
    },
    Text {
        content: String,
        pos_px: Vec2,
        font_size_px: f32,
        color_rgba: [f32; 4],
    },
}

/// Immediate-mode GPU 2D vector, sprite, and MSDF text canvas retaining internal command buffers
/// across frames for zero steady-state allocations.
#[derive(Clone, Debug, Default)]
pub struct Canvas2D {
    clear_color: Option<Color>,
    items: Vec<CanvasDrawItem>,
}

impl Canvas2D {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            clear_color: None,
            items: Vec::new(),
        }
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.clear_color.is_none() && self.items.is_empty()
    }

    /// Resets queued draw items while preserving allocated `Vec` capacity.
    pub fn reset_frame(&mut self) {
        self.clear_color = None;
        self.items.clear();
    }

    /// Moves all queued draw items from `other` onto the end of `self` in `O(1)` amortized time,
    /// preserving allocated capacity in both canvases.
    pub fn append_from(&mut self, other: &mut Self) {
        self.items.append(&mut other.items);
    }

    /// Fills the entire 2D viewport background with `color` prior to drawing canvas items.
    pub fn clear(&mut self, color: Color) {
        self.clear_color = Some(color);
    }

    /// Draws a crisp `2×2` pixel dot at `pos`.
    pub fn pixel(&mut self, pos: Vec2, color: Color) {
        self.rect(Rect::new(pos.x - 1.0, pos.y - 1.0, 2.0, 2.0), color);
    }

    /// Draws a filled axis-aligned [`Rect`].
    pub fn rect(&mut self, rect: Rect, color: Color) {
        self.rounded_rect(rect, 0.0, color);
    }

    /// Draws an anti-aliased filled rounded rectangle.
    pub fn rounded_rect(&mut self, rect: Rect, corner_radius: f32, color: Color) {
        if rect.width <= 0.0 || rect.height <= 0.0 {
            return;
        }
        self.items
            .push(CanvasDrawItem::Quad(GpuUiQuadCmd::sdf_rounded_rect(
                [rect.x, rect.y, rect.width, rect.height],
                corner_radius.max(0.0),
                0.0,
                color.to_array(),
                [0.0; 4],
            )));
    }

    /// Draws an anti-aliased outlined [`Rect`] with `stroke_width` pixels.
    pub fn rect_stroke(&mut self, rect: Rect, stroke_width: f32, color: Color) {
        self.rounded_rect_stroke(rect, 0.0, stroke_width, color);
    }

    /// Draws an anti-aliased outlined rounded rectangle.
    pub fn rounded_rect_stroke(
        &mut self,
        rect: Rect,
        corner_radius: f32,
        stroke_width: f32,
        color: Color,
    ) {
        if rect.width <= 0.0 || rect.height <= 0.0 || stroke_width <= 0.0 {
            return;
        }
        self.items
            .push(CanvasDrawItem::Quad(GpuUiQuadCmd::sdf_rounded_rect(
                [rect.x, rect.y, rect.width, rect.height],
                corner_radius.max(0.0),
                stroke_width,
                [0.0; 4],
                color.to_array(),
            )));
    }

    /// Draws a GPU signed-distance anti-aliased filled circle.
    pub fn circle(&mut self, center: Vec2, radius: f32, color: Color) {
        let r = radius.max(0.5);
        let d = r * 2.0;
        self.items
            .push(CanvasDrawItem::Quad(GpuUiQuadCmd::sdf_rounded_rect(
                [center.x - r, center.y - r, d, d],
                r,
                0.0,
                color.to_array(),
                [0.0; 4],
            )));
    }

    /// Draws a GPU signed-distance anti-aliased circle outline.
    pub fn circle_stroke(&mut self, center: Vec2, radius: f32, stroke_width: f32, color: Color) {
        let r = radius.max(0.5);
        let d = r * 2.0;
        self.items
            .push(CanvasDrawItem::Quad(GpuUiQuadCmd::sdf_rounded_rect(
                [center.x - r, center.y - r, d, d],
                r,
                stroke_width.max(1.0),
                [0.0; 4],
                color.to_array(),
            )));
    }

    /// Draws an anti-aliased annular ring between `inner_radius` and `outer_radius`.
    pub fn ring(&mut self, center: Vec2, inner_radius: f32, outer_radius: f32, color: Color) {
        let out_r = outer_radius.max(inner_radius + 0.5);
        let thickness = (out_r - inner_radius.max(0.0)).max(0.5);
        self.circle_stroke(center, out_r, thickness, color);
    }

    /// Draws an anti-aliased GPU capsule line segment between `start` and `end`.
    pub fn line(&mut self, start: Vec2, end: Vec2, thickness: f32, color: Color) {
        self.items.push(CanvasDrawItem::Quad(GpuUiQuadCmd::sdf_line(
            start,
            end,
            thickness,
            color.to_array(),
        )));
    }

    /// Connects an ordered slice of 2D `points` with anti-aliased line segments.
    pub fn polyline(&mut self, points: &[Vec2], thickness: f32, color: Color) {
        for seg in points.windows(2) {
            self.line(seg[0], seg[1], thickness, color);
        }
    }

    /// Draws an outlined regular `sides`-gon (`sides >= 3`) rotated by `rotation_rad`.
    pub fn polygon_stroke(
        &mut self,
        center: Vec2,
        sides: usize,
        radius: f32,
        rotation_rad: f32,
        thickness: f32,
        color: Color,
    ) {
        let n = sides.clamp(3, 64);
        let mut prev = Vec2::ZERO;
        let mut first = Vec2::ZERO;
        for i in 0..n {
            let ang = rotation_rad + (i as f32 / n as f32) * TAU;
            let (s, c) = ang.sin_cos();
            let pt = center + Vec2::new(c * radius, s * radius);
            if i == 0 {
                first = pt;
            } else {
                self.line(prev, pt, thickness, color);
            }
            prev = pt;
        }
        self.line(prev, first, thickness, color);
    }

    /// Draws a smooth cubic Bezier curve `B(t)` (`t in [0, 1]`) subdivided into `segments`.
    #[allow(clippy::too_many_arguments)]
    pub fn cubic_bezier(
        &mut self,
        p0: Vec2,
        c1: Vec2,
        c2: Vec2,
        p3: Vec2,
        segments: usize,
        thickness: f32,
        color: Color,
    ) {
        let segs = segments.clamp(4, 128);
        let mut prev = p0;
        for i in 1..=segs {
            let t = (i as f32) / (segs as f32);
            let omt = 1.0 - t;
            let pt = p0 * (omt * omt * omt)
                + c1 * (3.0 * omt * omt * t)
                + c2 * (3.0 * omt * t * t)
                + p3 * (t * t * t);
            self.line(prev, pt, thickness, color);
            prev = pt;
        }
    }

    /// Draws a smooth Catmull-Rom spline passing through `points` (`points.len() >= 2`).
    pub fn catmull_rom(
        &mut self,
        points: &[Vec2],
        segments_per_span: usize,
        thickness: f32,
        color: Color,
    ) {
        if points.len() < 2 {
            return;
        }
        let segs = segments_per_span.clamp(3, 64);
        let last = points.len() - 1;
        for span in 0..last {
            let p0 = points[span.saturating_sub(1)];
            let p1 = points[span];
            let p2 = points[span + 1];
            let p3 = points[(span + 2).min(last)];
            let mut prev = p1;
            for step in 1..=segs {
                let t = (step as f32) / (segs as f32);
                let t2 = t * t;
                let t3 = t2 * t;
                let pt = (p1 * 2.0
                    + (p2 - p0) * t
                    + (p0 * 2.0 - p1 * 5.0 + p2 * 4.0 - p3) * t2
                    + (-p0 + p1 * 3.0 - p2 * 3.0 + p3) * t3)
                    * 0.5;
                self.line(prev, pt, thickness, color);
                prev = pt;
            }
        }
    }

    /// Draws a textured 2D sprite from registered `texture_id` (`EngineContext::register_image`).
    pub fn sprite(&mut self, texture_id: u32, dst: Rect, tint: Color) {
        self.sprite_uv(texture_id, dst, Vec2::ZERO, Vec2::ONE, tint);
    }

    /// Draws a sub-UV region (`uv_min..uv_max`, e.g. a sprite-sheet animation frame) from `texture_id`.
    pub fn sprite_uv(
        &mut self,
        texture_id: u32,
        dst: Rect,
        uv_min: Vec2,
        uv_max: Vec2,
        tint: Color,
    ) {
        if dst.width <= 0.0 || dst.height <= 0.0 {
            return;
        }
        self.items.push(CanvasDrawItem::Sprite {
            rect_px: [dst.x, dst.y, dst.width, dst.height],
            uv_rect: [uv_min.x, uv_min.y, uv_max.x, uv_max.y],
            tint_rgba: tint.to_array(),
            texture_id,
        });
    }

    /// Sorts `batcher` by `(layer, atlas_texture_id, z_order)` and appends all queued sprites into
    /// this canvas in deterministic painter order before clearing `batcher`.
    pub fn extend_from_sprite_batcher(&mut self, batcher: &mut SpriteBatcher) {
        let _ = batcher.build_batches();
        for s in batcher.sorted_sprites() {
            if s.size.x > 0.0 && s.size.y > 0.0 {
                self.items.push(CanvasDrawItem::Sprite {
                    rect_px: [s.position.x, s.position.y, s.size.x, s.size.y],
                    uv_rect: [s.uv_min.x, s.uv_min.y, s.uv_max.x, s.uv_max.y],
                    tint_rgba: [s.tint.x, s.tint.y, s.tint.z, s.tint.w],
                    texture_id: s.atlas_texture_id,
                });
            }
        }
        batcher.clear();
    }

    /// Emits view-culled, flipbook-animated, depth-sorted [`TilemapLayer`] sprites directly onto this canvas.
    #[allow(clippy::too_many_arguments)]
    pub fn tilemap_layer(
        &mut self,
        layer: &TilemapLayer,
        projection: TilemapProjection,
        tile_size: Vec2,
        view_min: Vec2,
        view_max: Vec2,
        time_secs: f32,
        atlas_cols: u32,
        atlas_rows: u32,
    ) -> usize {
        let mut temp_batch = SpriteBatcher::new();
        let count = layer.emit_visible_sprites(
            projection,
            tile_size,
            view_min,
            view_max,
            time_secs,
            atlas_cols,
            atlas_rows,
            &mut temp_batch,
        );
        self.extend_from_sprite_batcher(&mut temp_batch);
        count
    }

    /// Draws crisp 3-channel GPU MSDF vector text at `pos_px` (`font_size_px` height).
    pub fn text(
        &mut self,
        content: impl Into<String>,
        pos_px: Vec2,
        font_size_px: f32,
        color: Color,
    ) {
        let s = content.into();
        if !s.is_empty() {
            self.items.push(CanvasDrawItem::Text {
                content: s,
                pos_px,
                font_size_px: font_size_px.clamp(8.0, 96.0),
                color_rgba: color.to_array(),
            });
        }
    }

    /// Estimates pixel width of `text` at `font_size_px` under the built-in MSDF proportional font.
    #[must_use]
    pub fn measure_text_width(text: &str, font_size_px: f32) -> f32 {
        let h = font_size_px.clamp(8.0, 96.0);
        text.chars()
            .map(|c| if c == ' ' { h * 0.35 } else { h * 0.56 })
            .sum()
    }

    /// Opens an idiomatic closure-scoped [`CameraCanvas2D`] lens transforming all nested 2D world
    /// coordinates, radii, and stroke widths through `camera` automatically.
    pub fn with_camera<F>(&mut self, camera: &Camera2D, draw_fn: F)
    where
        F: FnOnce(&mut CameraCanvas2D<'_>),
    {
        let mut view = CameraCanvas2D {
            canvas: self,
            camera: *camera,
        };
        draw_fn(&mut view);
    }

    /// Drains all queued canvas commands for the current frame into GPU quad & MSDF glyph buffers.
    pub fn drain_into_gpu_batches<F>(
        &mut self,
        viewport_w: u32,
        viewport_h: u32,
        atlas: &MsdfGlyphAtlas,
        mut resolve_tex_tile: F,
        out_quads: &mut Vec<GpuUiQuadCmd>,
        out_glyphs: &mut Vec<GpuMsdfGlyphCmd>,
    ) where
        F: FnMut(u32) -> f32,
    {
        if let Some(bg) = self.clear_color.take() {
            out_quads.push(GpuUiQuadCmd::sdf_rounded_rect(
                [0.0, 0.0, viewport_w as f32, viewport_h as f32],
                0.0,
                0.0,
                bg.to_array(),
                [0.0; 4],
            ));
        }

        for item in self.items.drain(..) {
            match item {
                CanvasDrawItem::Quad(q) => out_quads.push(q),
                CanvasDrawItem::Sprite {
                    rect_px,
                    uv_rect,
                    tint_rgba,
                    texture_id,
                } => {
                    let tile = resolve_tex_tile(texture_id);
                    out_quads.push(GpuUiQuadCmd::textured_sprite(
                        rect_px, uv_rect, tint_rgba, tile,
                    ));
                }
                CanvasDrawItem::Text {
                    content,
                    pos_px,
                    font_size_px,
                    color_rgba,
                } => {
                    let mut cursor_x = pos_px.x.round();
                    let baseline_y = pos_px.y.round();
                    for ch in content.chars() {
                        if ch == ' ' {
                            cursor_x += font_size_px * 0.35;
                            continue;
                        }
                        let upper = ch.to_ascii_uppercase();
                        if let Some(metric) =
                            atlas.metrics.get(&upper).or_else(|| atlas.metrics.get(&ch))
                        {
                            let gw = font_size_px * metric.width_em;
                            out_glyphs.push(GpuMsdfGlyphCmd {
                                rect_px: [cursor_x, baseline_y, gw, font_size_px],
                                uv_rect: [
                                    metric.uv_min.x,
                                    metric.uv_min.y,
                                    metric.uv_max.x,
                                    metric.uv_max.y,
                                ],
                                color_rgba,
                            });
                            cursor_x += font_size_px * metric.advance_em;
                        } else {
                            cursor_x += font_size_px * 0.48;
                        }
                    }
                }
            }
        }
    }
}

/// Scoped 2D world-space drawing lens created by [`Canvas2D::with_camera`].
#[derive(Debug)]
pub struct CameraCanvas2D<'a> {
    canvas: &'a mut Canvas2D,
    camera: Camera2D,
}

impl CameraCanvas2D<'_> {
    #[inline]
    #[must_use]
    pub const fn camera(&self) -> &Camera2D {
        &self.camera
    }

    pub fn rect(&mut self, world_rect: Rect, color: Color) {
        self.canvas
            .rect(self.camera.world_rect_to_screen(world_rect), color);
    }

    pub fn rounded_rect(&mut self, world_rect: Rect, world_radius: f32, color: Color) {
        let z = self.camera.zoom.max(1e-4);
        self.canvas.rounded_rect(
            self.camera.world_rect_to_screen(world_rect),
            world_radius * z,
            color,
        );
    }

    pub fn rect_stroke(&mut self, world_rect: Rect, world_stroke: f32, color: Color) {
        let z = self.camera.zoom.max(1e-4);
        self.canvas.rect_stroke(
            self.camera.world_rect_to_screen(world_rect),
            (world_stroke * z).max(1.0),
            color,
        );
    }

    pub fn circle(&mut self, world_center: Vec2, world_radius: f32, color: Color) {
        let z = self.camera.zoom.max(1e-4);
        self.canvas.circle(
            self.camera.world_to_screen(world_center),
            world_radius * z,
            color,
        );
    }

    pub fn circle_stroke(
        &mut self,
        world_center: Vec2,
        world_radius: f32,
        world_stroke: f32,
        color: Color,
    ) {
        let z = self.camera.zoom.max(1e-4);
        self.canvas.circle_stroke(
            self.camera.world_to_screen(world_center),
            world_radius * z,
            (world_stroke * z).max(1.0),
            color,
        );
    }

    pub fn line(&mut self, world_a: Vec2, world_b: Vec2, world_thickness: f32, color: Color) {
        let z = self.camera.zoom.max(1e-4);
        self.canvas.line(
            self.camera.world_to_screen(world_a),
            self.camera.world_to_screen(world_b),
            (world_thickness * z).max(1.0),
            color,
        );
    }

    pub fn sprite(&mut self, texture_id: u32, world_dst: Rect, tint: Color) {
        self.canvas.sprite(
            texture_id,
            self.camera.world_rect_to_screen(world_dst),
            tint,
        );
    }

    /// Emits view-culled, flipbook-animated, depth-sorted [`TilemapLayer`] tiles transformed through
    /// this [`Camera2D`] onto the underlying [`Canvas2D`].
    #[allow(clippy::too_many_arguments)]
    pub fn tilemap_layer(
        &mut self,
        layer: &TilemapLayer,
        projection: TilemapProjection,
        world_tile_size: Vec2,
        viewport_size: Vec2,
        time_secs: f32,
        atlas_cols: u32,
        atlas_rows: u32,
    ) -> usize {
        let view_min = self.camera.screen_to_world(Vec2::ZERO);
        let view_max = self.camera.screen_to_world(viewport_size);
        let min_xy = Vec2::new(view_min.x.min(view_max.x), view_min.y.min(view_max.y));
        let max_xy = Vec2::new(view_min.x.max(view_max.x), view_min.y.max(view_max.y));
        let mut temp_batch = SpriteBatcher::new();
        let count = layer.emit_visible_sprites(
            projection,
            world_tile_size,
            min_xy,
            max_xy,
            time_secs,
            atlas_cols,
            atlas_rows,
            &mut temp_batch,
        );
        let _ = temp_batch.build_batches();
        for s in temp_batch.sorted_sprites() {
            let dst = self.camera.world_rect_to_screen(Rect::new(
                s.position.x,
                s.position.y,
                s.size.x,
                s.size.y,
            ));
            self.canvas.sprite_uv(
                s.atlas_texture_id,
                dst,
                s.uv_min,
                s.uv_max,
                Color::new(s.tint.x, s.tint.y, s.tint.z, s.tint.w),
            );
        }
        count
    }

    pub fn text(
        &mut self,
        content: impl Into<String>,
        world_pos: Vec2,
        world_font_size: f32,
        color: Color,
    ) {
        let z = self.camera.zoom.max(1e-4);
        self.canvas.text(
            content,
            self.camera.world_to_screen(world_pos),
            world_font_size * z,
            color,
        );
    }

    /// Draws a 2D reference world grid centered around `(0, 0)` with `cell_size` spacing.
    pub fn grid(&mut self, half_cells: i32, cell_size: f32, color: Color) {
        let n = half_cells.clamp(1, 64);
        let extent = (n as f32) * cell_size;
        for i in -n..=n {
            let coord = (i as f32) * cell_size;
            let c = if i == 0 {
                color.with_alpha((color.a * 2.2).min(1.0))
            } else {
                color
            };
            self.line(Vec2::new(coord, -extent), Vec2::new(coord, extent), 1.0, c);
            self.line(Vec2::new(-extent, coord), Vec2::new(extent, coord), 1.0, c);
        }
    }
}
