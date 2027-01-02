#![forbid(unsafe_code)]
//! `monorok-ui`: Lite-tier 2D instanced `SpriteBatcher` (`REN-L01`), SDF glyph layout
//! (`TXT-002`), hot-reloadable localization `StringTable` (`A11Y-001`), and resolution-independent
//! retained Flexbox UI layout + `AccessRole` semantic accessibility tree (`UI-001`, `A11Y-002`).

pub mod gpu_batch;
pub mod immediate;
pub mod text_bidi;

pub use immediate::{
    eval_math_expr, AreaSplitLayout, CommandPaletteEntry, DragPayload, DragPayloadKind,
    DragResponse, FlameSegment, GraphLink, GraphNode, GraphPin, ImmediateUi, NodeCanvasResponse,
    NodeCanvasState, PieSlice, StatusHint, TimelineScrubberResponse, UiId, UiInputFrame, UiLayer,
    UiTheme, ViewportOverlayAnchor, WorkspacePreset, WorkspaceRects,
};

pub use gpu_batch::{
    append_ui_gpu_batches_into, build_ui_gpu_batches, encode_msdf_glyphs_bytes,
    encode_msdf_glyphs_bytes_into, encode_ui_quads_bytes, encode_ui_quads_bytes_into,
    GpuMsdfGlyphCmd, GpuUiPassUniforms, GpuUiQuadCmd,
};
pub use monorok_2d::{
    build_default_msdf_atlas, canvas2d, color_contour_edges, dynamic_msdf, layout_sdf_text_line,
    msdf, sample_msdf_median, synthesize_unicode_glyph_contours, tilemap, CameraCanvas2D, Canvas2D,
    DynamicMsdfFontAtlas, MsdfContour, MsdfGlyphAtlas, MsdfSegment, PositionedGlyph,
    SdfGlyphMetric, Sprite, SpriteBatcher, SpriteDrawBatch, TileFlipbook, TilemapLayer,
    TilemapProjection,
};
pub use text_bidi::{
    expand_nine_slice_sprites, shape_bidi_runs, FontFallbackChain, PluralCategory, ShapedTextRun,
    TextDirection,
};

use std::collections::BTreeMap;

use monorok_math::{Vec2, Vec4};

// ============================================================================
// Localization String Table & SDF Text Layout (`TXT-002`, `A11Y-001`)
// ============================================================================

/// Multi-locale string lookup table supporting `{key}` interpolation and fallback locales (`A11Y-001`).
#[derive(Clone, Debug)]
pub struct StringTable {
    pub active_locale: String,
    pub fallback_locale: String,
    locales: BTreeMap<String, BTreeMap<String, String>>,
}

impl Default for StringTable {
    fn default() -> Self {
        Self::new("en-AU")
    }
}

impl StringTable {
    #[must_use]
    pub fn new(default_locale: impl Into<String>) -> Self {
        let loc = default_locale.into();
        Self {
            active_locale: loc.clone(),
            fallback_locale: loc,
            locales: BTreeMap::new(),
        }
    }

    pub fn insert(
        &mut self,
        locale: impl Into<String>,
        key: impl Into<String>,
        template: impl Into<String>,
    ) {
        self.locales
            .entry(locale.into())
            .or_default()
            .insert(key.into(), template.into());
    }

    #[must_use]
    pub fn get(&self, key: &str) -> Option<&str> {
        self.locales
            .get(&self.active_locale)
            .and_then(|m| m.get(key))
            .or_else(|| {
                self.locales
                    .get(&self.fallback_locale)
                    .and_then(|m| m.get(key))
            })
            .map(String::as_str)
    }

    #[must_use]
    pub fn format(&self, key: &str, args: &[(&str, &str)]) -> String {
        let Some(template) = self.get(key) else {
            return format!("[[missing:{key}]]");
        };
        let mut result = template.to_string();
        for &(k, v) in args {
            result = result.replace(&format!("{{{k}}}"), v);
        }
        result
    }
}

// ============================================================================
// Retained Flexbox UI & Semantic Accessibility Tree (`UI-001`, `A11Y-002`)
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct UiNodeId(pub u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FlexDirection {
    Row,
    Column,
}

/// Screen-reader semantic role (`AccessKit`-compatible, `A11Y-002`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AccessRole {
    Panel,
    Button,
    Label,
    Slider,
    Heading,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct UiStyle {
    pub direction: FlexDirection,
    pub padding: f32,
    pub gap: f32,
    pub fixed_width: Option<f32>,
    pub fixed_height: Option<f32>,
    pub flex_grow: f32,
}

impl Default for UiStyle {
    fn default() -> Self {
        Self {
            direction: FlexDirection::Column,
            padding: 0.0,
            gap: 0.0,
            fixed_width: None,
            fixed_height: None,
            flex_grow: 0.0,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ComputedRect {
    pub x: f32,
    pub y: f32,
    pub width: f32,
    pub height: f32,
}

impl ComputedRect {
    #[must_use]
    pub fn contains(self, pt: Vec2) -> bool {
        pt.x >= self.x
            && pt.x <= self.x + self.width
            && pt.y >= self.y
            && pt.y <= self.y + self.height
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct AccessSemanticNode {
    pub id: UiNodeId,
    pub role: AccessRole,
    pub label: String,
    pub bounds: ComputedRect,
    pub focusable: bool,
}

#[derive(Clone, Debug)]
struct UiNode {
    id: UiNodeId,
    role: AccessRole,
    label: String,
    style: UiStyle,
    focusable: bool,
    children: Vec<UiNodeId>,
    computed: ComputedRect,
}

/// Retained UI layout tree shared by game HUDs and the M3 editor (`UI-001`, `A11Y-002`).
#[derive(Clone, Debug)]
pub struct UiTree {
    nodes: Vec<UiNode>,
    focused: Option<UiNodeId>,
    pub ui_scale: f32,
    mutation_generation: u64,
    last_layout_key: Option<(u64, u32, u32, u32)>,
}

impl Default for UiTree {
    fn default() -> Self {
        Self::new(1.0)
    }
}

impl UiTree {
    #[must_use]
    pub fn new(ui_scale: f32) -> Self {
        let root = UiNode {
            id: UiNodeId(0),
            role: AccessRole::Panel,
            label: "RootViewport".to_string(),
            style: UiStyle::default(),
            focusable: false,
            children: Vec::new(),
            computed: ComputedRect::default(),
        };
        Self {
            nodes: vec![root],
            focused: None,
            ui_scale: ui_scale.clamp(0.5, 4.0),
            mutation_generation: 1,
            last_layout_key: None,
        }
    }

    #[must_use]
    pub const fn mutation_generation(&self) -> u64 {
        self.mutation_generation
    }

    pub fn set_root_style(&mut self, style: UiStyle) {
        if self.nodes[0].style != style {
            self.nodes[0].style = style;
            self.mutation_generation = self.mutation_generation.wrapping_add(1);
        }
    }

    /// Resets the tree back to its empty root viewport node so dynamic HUD overlays can rebuild
    /// labels cleanly each frame without reallocating `UiTree`.
    pub fn clear(&mut self) {
        self.nodes.truncate(1);
        self.nodes[0].children.clear();
        self.focused = None;
        self.mutation_generation = self.mutation_generation.wrapping_add(1);
        self.last_layout_key = None;
    }

    #[must_use]
    pub const fn focused_node(&self) -> Option<UiNodeId> {
        self.focused
    }

    pub fn set_focused_node(&mut self, node: Option<UiNodeId>) {
        self.focused = node;
    }

    pub fn add_child(
        &mut self,
        parent: UiNodeId,
        role: AccessRole,
        label: impl Into<String>,
        style: UiStyle,
        focusable: bool,
    ) -> UiNodeId {
        let parent_idx = parent.0 as usize;
        if parent_idx >= self.nodes.len() {
            return UiNodeId(u32::MAX);
        }
        let id = UiNodeId(self.nodes.len() as u32);
        self.nodes.push(UiNode {
            id,
            role,
            label: label.into(),
            style,
            focusable,
            children: Vec::new(),
            computed: ComputedRect::default(),
        });
        self.nodes[parent_idx].children.push(id);
        self.mutation_generation = self.mutation_generation.wrapping_add(1);
        id
    }

    /// Computes scaled Flexbox rectangles across the entire tree (`UI-001`, `A11Y-002`),
    /// skipping redundant traversal in `O(1)` when neither tree structure nor viewport changed.
    pub fn compute_layout(&mut self, viewport_width: f32, viewport_height: f32) {
        let key = (
            self.mutation_generation,
            viewport_width.to_bits(),
            viewport_height.to_bits(),
            self.ui_scale.to_bits(),
        );
        if self.last_layout_key == Some(key) {
            return;
        }
        let root_rect = ComputedRect {
            x: 0.0,
            y: 0.0,
            width: viewport_width,
            height: viewport_height,
        };
        self.layout_subtree(UiNodeId(0), root_rect);
        self.last_layout_key = Some(key);
    }

    fn layout_subtree(&mut self, node_id: UiNodeId, rect: ComputedRect) {
        let idx = node_id.0 as usize;
        self.nodes[idx].computed = rect;
        let style = self.nodes[idx].style;
        let child_len = self.nodes[idx].children.len();
        if child_len == 0 {
            return;
        }

        let scale = self.ui_scale;
        let pad = style.padding * scale;
        let gap = style.gap * scale;
        let inner_w = (rect.width - 2.0 * pad).max(0.0);
        let inner_h = (rect.height - 2.0 * pad).max(0.0);
        let total_gaps = gap * ((child_len - 1) as f32);

        let mut fixed_sum = 0.0_f32;
        let mut grow_sum = 0.0_f32;
        for ci in 0..child_len {
            let cid = self.nodes[idx].children[ci];
            let cs = self.nodes[cid.0 as usize].style;
            let fixed_main = match style.direction {
                FlexDirection::Row => cs.fixed_width,
                FlexDirection::Column => cs.fixed_height,
            };
            if let Some(fw) = fixed_main {
                fixed_sum += fw * scale;
            } else {
                grow_sum += cs.flex_grow.max(0.0);
            }
        }

        let main_avail = match style.direction {
            FlexDirection::Row => inner_w,
            FlexDirection::Column => inner_h,
        };
        let remaining_flex = (main_avail - fixed_sum - total_gaps).max(0.0);

        let mut cursor_main = match style.direction {
            FlexDirection::Row => rect.x + pad,
            FlexDirection::Column => rect.y + pad,
        };

        for ci in 0..child_len {
            let cid = self.nodes[idx].children[ci];
            let cs = self.nodes[cid.0 as usize].style;
            let flex_share = if grow_sum > 0.0 {
                remaining_flex * (cs.flex_grow.max(0.0) / grow_sum)
            } else {
                0.0
            };
            let child_rect = match style.direction {
                FlexDirection::Row => {
                    let w = cs.fixed_width.map_or(flex_share, |fw| fw * scale);
                    let h = cs
                        .fixed_height
                        .map_or(inner_h, |fh| (fh * scale).min(inner_h));
                    let r = ComputedRect {
                        x: cursor_main,
                        y: rect.y + pad,
                        width: w,
                        height: h,
                    };
                    cursor_main += w + gap;
                    r
                }
                FlexDirection::Column => {
                    let h = cs.fixed_height.map_or(flex_share, |fh| fh * scale);
                    let w = cs
                        .fixed_width
                        .map_or(inner_w, |fw| (fw * scale).min(inner_w));
                    let r = ComputedRect {
                        x: rect.x + pad,
                        y: cursor_main,
                        width: w,
                        height: h,
                    };
                    cursor_main += h + gap;
                    r
                }
            };
            self.layout_subtree(cid, child_rect);
        }
    }

    #[must_use]
    pub fn rect(&self, id: UiNodeId) -> Option<ComputedRect> {
        self.nodes.get(id.0 as usize).map(|n| n.computed)
    }

    fn hit_test_topmost(&self, node_id: UiNodeId, point: Vec2) -> Option<UiNodeId> {
        let node = self.nodes.get(node_id.0 as usize)?;
        // Children are painted above their parent; later siblings above earlier siblings.
        for &child_id in node.children.iter().rev() {
            if let Some(hit) = self.hit_test_topmost(child_id, point) {
                return Some(hit);
            }
        }
        node.computed.contains(point).then_some(node.id)
    }

    /// Deepest focusable/interactive widget containing `point`, respecting occlusion by
    /// non-focusable panels painted on top.
    #[must_use]
    pub fn hit_test(&self, point: Vec2) -> Option<UiNodeId> {
        let top = self.hit_test_topmost(UiNodeId(0), point)?;
        let node = self.nodes.get(top.0 as usize)?;
        node.focusable.then_some(top)
    }

    /// Advances keyboard/gamepad focus to the next `focusable` element (`A11Y-002`).
    pub fn focus_next(&mut self) -> Option<UiNodeId> {
        let focusables: Vec<UiNodeId> = self
            .nodes
            .iter()
            .filter(|n| n.focusable)
            .map(|n| n.id)
            .collect();
        if focusables.is_empty() {
            self.focused = None;
            return None;
        }
        let next = match self.focused {
            None => focusables[0],
            Some(curr) => {
                let pos = focusables.iter().position(|&id| id == curr).unwrap_or(0);
                focusables[(pos + 1) % focusables.len()]
            }
        };
        self.focused = Some(next);
        Some(next)
    }

    /// Iterates laid-out semantic widgets in place without cloning strings or allocating a `Vec`.
    pub fn iter_semantic_nodes(
        &self,
    ) -> impl Iterator<Item = (UiNodeId, AccessRole, &str, ComputedRect, bool)> {
        self.nodes
            .iter()
            .map(|n| (n.id, n.role, n.label.as_str(), n.computed, n.focusable))
    }

    /// Exports the `AccessKit`-compatible semantic widget list (`A11Y-002`).
    #[must_use]
    pub fn export_accessibility_tree(&self) -> Vec<AccessSemanticNode> {
        self.nodes
            .iter()
            .map(|n| AccessSemanticNode {
                id: n.id,
                role: n.role,
                label: n.label.clone(),
                bounds: n.computed,
                focusable: n.focusable,
            })
            .collect()
    }
}

// ============================================================================
// Accessibility: Color-Blind Daltonization, Closed Captions & Motion (`A11Y-002`)
// ============================================================================

/// Color-vision deficiency compensation mode (`A11Y-002`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ColorBlindMode {
    #[default]
    None,
    Protanopia,
    Deuteranopia,
    Tritanopia,
}

impl ColorBlindMode {
    /// Applies a Daltonization color-contrast remapping so red/green or blue/yellow cues remain
    /// distinguishable (`A11Y-002`).
    #[must_use]
    pub fn transform_rgba(self, color: Vec4) -> Vec4 {
        let (r, g, b) = (color.x, color.y, color.z);
        let (nr, ng, nb) = match self {
            Self::None => (r, g, b),
            Self::Protanopia => {
                let sim_r = 0.56667 * r + 0.43333 * g;
                let sim_g = 0.55833 * r + 0.44167 * g;
                let sim_b = 0.24167 * g + 0.75833 * b;
                let err_r = r - sim_r;
                (
                    sim_r,
                    (sim_g + 0.7 * err_r).clamp(0.0, 1.0),
                    (sim_b + 0.7 * err_r).clamp(0.0, 1.0),
                )
            }
            Self::Deuteranopia => {
                let sim_r = 0.625 * r + 0.375 * g;
                let sim_g = 0.70 * r + 0.30 * g;
                let sim_b = 0.30 * g + 0.70 * b;
                let err_g = g - sim_g;
                (
                    (sim_r + 0.7 * err_g).clamp(0.0, 1.0),
                    sim_g,
                    (sim_b + 0.7 * err_g).clamp(0.0, 1.0),
                )
            }
            Self::Tritanopia => {
                let sim_r = 0.95 * r + 0.05 * g;
                let sim_g = 0.43333 * g + 0.56667 * b;
                let sim_b = 0.475 * g + 0.525 * b;
                let err_b = b - sim_b;
                (
                    (sim_r + 0.7 * err_b).clamp(0.0, 1.0),
                    (sim_g + 0.7 * err_b).clamp(0.0, 1.0),
                    sim_b,
                )
            }
        };
        Vec4::new(nr, ng, nb, color.w)
    }
}

/// Active subtitle or closed-caption entry (`A11Y-002`).
#[derive(Clone, Debug, PartialEq)]
pub struct CaptionEntry {
    pub speaker: String,
    pub text: String,
    pub is_sfx: bool,
    pub remaining_sec: f32,
}

/// User-configurable accessibility profile (`A11Y-002`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AccessibilitySettings {
    pub ui_scale: f32,
    pub color_blind_mode: ColorBlindMode,
    pub captions_enabled: bool,
    pub sfx_captions_enabled: bool,
    pub motion_intensity_scale: f32,
}

impl Default for AccessibilitySettings {
    fn default() -> Self {
        Self {
            ui_scale: 1.0,
            color_blind_mode: ColorBlindMode::None,
            captions_enabled: true,
            sfx_captions_enabled: true,
            motion_intensity_scale: 1.0,
        }
    }
}

/// Timed closed-caption queue filtering dialogue and `[SFX]` cues per [`AccessibilitySettings`] (`A11Y-002`).
#[derive(Clone, Debug, Default)]
pub struct CaptionQueue {
    entries: Vec<CaptionEntry>,
}

impl CaptionQueue {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            entries: Vec::new(),
        }
    }

    pub fn push(
        &mut self,
        settings: &AccessibilitySettings,
        speaker: impl Into<String>,
        text: impl Into<String>,
        is_sfx: bool,
        duration_sec: f32,
    ) {
        if !settings.captions_enabled || (is_sfx && !settings.sfx_captions_enabled) {
            return;
        }
        self.entries.push(CaptionEntry {
            speaker: speaker.into(),
            text: text.into(),
            is_sfx,
            remaining_sec: duration_sec.max(0.25),
        });
    }

    pub fn tick(&mut self, dt_sec: f32) {
        for entry in &mut self.entries {
            entry.remaining_sec -= dt_sec;
        }
        self.entries.retain(|e| e.remaining_sec > 0.0);
    }

    #[must_use]
    pub fn active_captions(&self) -> &[CaptionEntry] {
        &self.entries
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sprite_batcher_coalesces_matching_layers_and_textures() {
        let mut batcher = SpriteBatcher::new();
        let make = |layer, tex, z| Sprite {
            position: Vec2::ZERO,
            size: Vec2::ONE,
            uv_min: Vec2::ZERO,
            uv_max: Vec2::ONE,
            tint: Vec4::new(1.0, 1.0, 1.0, 1.0),
            layer,
            z_order: z,
            atlas_texture_id: tex,
            ..Sprite::default()
        };
        batcher.push(make(1, 20, 5));
        batcher.push(make(0, 10, 2));
        batcher.push(make(0, 10, 1));

        let batches = batcher.build_batches();
        assert_eq!(batches.len(), 2);
        assert_eq!(batches[0].layer, 0);
        assert_eq!(batches[0].instance_count, 2);
        assert_eq!(batches[1].layer, 1);
        assert_eq!(batches[1].instance_count, 1);
    }

    #[test]
    fn flexbox_ui_scales_independently_hit_tests_and_exports_a11y_tree() {
        let mut ui = UiTree::new(1.5);
        ui.set_root_style(UiStyle {
            direction: FlexDirection::Column,
            padding: 10.0,
            gap: 8.0,
            ..UiStyle::default()
        });
        let btn_play = ui.add_child(
            UiNodeId(0),
            AccessRole::Button,
            "Start Campaign",
            UiStyle {
                fixed_height: Some(40.0),
                ..UiStyle::default()
            },
            true,
        );
        let btn_quit = ui.add_child(
            UiNodeId(0),
            AccessRole::Button,
            "Exit to Desktop",
            UiStyle {
                fixed_height: Some(40.0),
                ..UiStyle::default()
            },
            true,
        );

        ui.compute_layout(1920.0, 1080.0);
        let r_play = ui.rect(btn_play).unwrap();
        // With ui_scale = 1.5: padding = 15, height = 60.
        assert!((r_play.y - 15.0).abs() < 1e-4);
        assert!((r_play.height - 60.0).abs() < 1e-4);
        assert_eq!(ui.hit_test(Vec2::new(100.0, 30.0)), Some(btn_play));
        assert_eq!(ui.focus_next(), Some(btn_play));
        assert_eq!(ui.focus_next(), Some(btn_quit));
        assert_eq!(ui.export_accessibility_tree().len(), 3);

        let mut strings = StringTable::new("en-AU");
        strings.insert("en-AU", "hud.hp", "HP: {val}");
        assert_eq!(strings.format("hud.hp", &[("val", "100")]), "HP: 100");

        let settings = AccessibilitySettings {
            color_blind_mode: ColorBlindMode::Deuteranopia,
            motion_intensity_scale: 0.25,
            ..AccessibilitySettings::default()
        };
        let remapped = settings
            .color_blind_mode
            .transform_rgba(Vec4::new(0.1, 0.9, 0.1, 1.0));
        assert!(remapped.z > 0.25);

        let mut captions = CaptionQueue::new();
        captions.push(&settings, "SFX", "[Obsidian Gate Unlocks]", true, 1.5);
        assert_eq!(captions.active_captions().len(), 1);
        captions.tick(2.0);
        assert_eq!(captions.active_captions(), &[]);

        // Verify BiDi run shaping (`TXT-001`), 9-slice (`REN-L01`), and pluralization (`A11Y-001`).
        let runs = shape_bidi_runs(
            "Quest \u{05E9}\u{05DC}\u{05D5}\u{05DD}!",
            TextDirection::Ltr,
            &FontFallbackChain::default(),
        );
        assert_eq!(runs.len(), 3);
        assert_eq!(runs[1].direction, TextDirection::Rtl);
        assert_eq!(runs[1].font_slot, 1);

        let nine = expand_nine_slice_sprites(
            ComputedRect {
                x: 0.0,
                y: 0.0,
                width: 200.0,
                height: 100.0,
            },
            12.0,
            0.25,
            Vec4::new(1.0, 1.0, 1.0, 1.0),
            0,
            0,
            1,
        );
        assert!((nine[4].size.x - 176.0).abs() < 1e-4);

        strings.insert("en-AU", "loot.shard.one", "{count} obsidian shard");
        strings.insert("en-AU", "loot.shard.other", "{count} obsidian shards");
        assert_eq!(strings.format_plural("loot.shard", 1), "1 obsidian shard");
        assert_eq!(strings.format_plural("loot.shard", 5), "5 obsidian shards");

        // Verify 3-channel MSDF sharp-corner glyph atlas & median evaluator (`TXT-002`).
        let msdf = build_default_msdf_atlas(24, 4.0);
        // Inside the vertical stem of 'L' (`x = 0.25`, `y_top_down = 0.40` -> contour `y = 0.60`): opaque!
        assert!(msdf.sample_coverage('L', Vec2::new(0.25, 0.40), 12.0) > 0.95);
        // Outside in the upper-right cutout of 'L' (`x = 0.60`, `y_top_down = 0.40`): transparent!
        assert!(msdf.sample_coverage('L', Vec2::new(0.60, 0.40), 12.0) < 0.05);
        // Right inside the sharp 90-degree bottom-left corner `(0.17, 0.83)` at high magnification: sharp!
        assert!(msdf.sample_coverage('L', Vec2::new(0.18, 0.82), 16.0) > 0.70);

        // Verify `2:1` Isometric Diamond tilemap picking, flipbook animation & grenade tile destruction!
        let tile_sz = Vec2::new(64.0, 32.0);
        let iso_w = TilemapProjection::IsometricDiamond.tile_to_world(3.5, 5.5, tile_sz);
        assert_eq!(
            TilemapProjection::IsometricDiamond.world_to_tile(iso_w, tile_sz),
            (3, 5)
        );
        let mut tmap = TilemapLayer::new(8, 8, 0, 1);
        tmap.rubble_tile_id = 9;
        tmap.set_tile(4, 4, 2, 10);
        assert_eq!(tmap.apply_explosion_damage(4, 4, 1, 15), 1);
        assert_eq!(tmap.tiles[4 * 8 + 4], 9);
    }

    #[test]
    fn flex_grow_zero_invalid_parent_no_orphan_and_hit_test_respects_occluding_panels() {
        let mut ui = UiTree::new(1.0);
        ui.set_root_style(UiStyle {
            direction: FlexDirection::Row,
            ..UiStyle::default()
        });
        let no_grow = ui.add_child(
            UiNodeId(0),
            AccessRole::Panel,
            "NoGrow",
            UiStyle {
                flex_grow: 0.0,
                ..UiStyle::default()
            },
            false,
        );
        let grower = ui.add_child(
            UiNodeId(0),
            AccessRole::Panel,
            "Grower",
            UiStyle {
                flex_grow: 1.0,
                ..UiStyle::default()
            },
            true,
        );
        // Invalid parent must not leak an orphan node into the tree.
        let count_before = ui.export_accessibility_tree().len();
        let bad = ui.add_child(
            UiNodeId(999),
            AccessRole::Button,
            "Orphan",
            UiStyle::default(),
            true,
        );
        assert_eq!(bad, UiNodeId(u32::MAX));
        assert!(ui.rect(bad).is_none());
        assert_eq!(ui.export_accessibility_tree().len(), count_before);

        // Add a non-focusable occluding panel inside `grower` covering its top-left 100x100 region.
        let _occluder = ui.add_child(
            grower,
            AccessRole::Panel,
            "OccludingOverlay",
            UiStyle {
                fixed_width: Some(100.0),
                fixed_height: Some(100.0),
                ..UiStyle::default()
            },
            false,
        );

        ui.compute_layout(400.0, 200.0);
        // `flex_grow: 0.0` must stay 0px wide; `flex_grow: 1.0` takes the full 400px!
        assert!((ui.rect(no_grow).unwrap().width - 0.0).abs() < 1e-4);
        assert!((ui.rect(grower).unwrap().width - 400.0).abs() < 1e-4);

        // Clicking inside the non-focusable occluding panel must NOT click through to `grower`.
        assert_eq!(ui.hit_test(Vec2::new(50.0, 50.0)), None);
        // Clicking outside the occluder hits `grower`.
        assert_eq!(ui.hit_test(Vec2::new(250.0, 50.0)), Some(grower));
    }
}
